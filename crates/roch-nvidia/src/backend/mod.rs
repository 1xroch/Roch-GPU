//! `NvApiBackend` port: the NVIDIA backend on NVAPI (plus NVML for watts and clock locks).
//!
//! Everything goes through the user-mode NVAPI library — no kernel driver. Writes need elevation.
//! The calls are the private NVAPI ones Afterburner / Inspector use:
//!   core/mem offset → SetPStates20 with a delta on the Graphics/Memory domain of P0;
//!   power limit     → ClientPowerPoliciesSetStatus (per-cent-mille: 100000 = 100 %);
//!   temp limit      → SetThermalPoliciesStatus (°C × 256);
//!   fans            → SetCoolerLevels (legacy) falling back to ClientFanCoolersSetControl (RTX 20+);
//!   voltage cap     → SetClockBoostLock, proved by read-back, else an NVML clock cap.
//!
//! Split by concern: [`caps`] (GetCapabilities), [`telemetry`] (telemetry, tuning state, clock
//! domains), [`curve`] (V/F curve and voltage lock), [`set`] (the other writes and reset),
//! [`diagnostics`] (the bug-report dump).

mod caps;
mod curve;
mod diagnostics;
mod set;
mod telemetry;

use std::any::Any;
use std::collections::{BTreeMap, HashMap};

use roch_core::{
    FanCurve, GpuBackend, GpuCapabilities, GpuDevice, GpuError, GpuGraphicsInfo, GpuIdentity, GpuTelemetry,
    GpuTuningState, Result, VfCurveSample,
};

use crate::nvapi::{self, GpuHandle, NvError};
use crate::nvml;
use crate::wrapper;

/// An internal failure: either a driver error (NVIDIAApiException / NVIDIANotSupportedException,
/// which some callers translate into their own message) or an already-worded backend error
/// (GpuBackendException).
#[derive(Debug, Clone)]
pub(crate) enum Fail {
    Nv(NvError),
    Gpu(GpuError),
    /// Any other .NET exception the C# could surface in a diagnostics section: (type, message).
    Other(&'static str, String),
}

impl From<NvError> for Fail {
    fn from(e: NvError) -> Self {
        Fail::Nv(e)
    }
}

impl From<GpuError> for Fail {
    fn from(e: GpuError) -> Self {
        Fail::Gpu(e)
    }
}

impl From<Fail> for GpuError {
    fn from(f: Fail) -> Self {
        match f {
            Fail::Nv(e) => e.into(),
            Fail::Gpu(e) => e,
            Fail::Other(_, m) => GpuError::new(m),
        }
    }
}

impl Fail {
    /// The C# exception type name, for the diagnostics' `<Type: message>` lines.
    pub(crate) fn type_name(&self) -> &'static str {
        match self {
            Fail::Nv(e) => e.type_name(),
            Fail::Gpu(_) => "GpuBackendException",
            Fail::Other(t, _) => t,
        }
    }

    pub(crate) fn message(&self) -> String {
        match self {
            Fail::Nv(e) => e.message(),
            Fail::Gpu(e) => e.message.clone(),
            Fail::Other(_, m) => m.clone(),
        }
    }
}

/// One private clock domain, as the CLI's `domains` verb lists it (the C# value tuple of
/// `ReadClockDomains`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ClockDomain {
    pub slot: i32,
    pub type_: i32,
    pub has_range: bool,
    pub min_mhz: i32,
    pub max_mhz: i32,
    pub measured_mhz: i32,
    pub offset_mhz: i32,
}

/// Marketing chip cuts and ROP counts are not exposed consistently by the driver. The device id is
/// read from the card; an unknown id stays unknown instead of borrowing a neighbour's specs.
const NVIDIA_PARTS: [(u16, &str, i32); 6] = [
    (0x2684, "AD102-300", 176),
    (0x2704, "AD103-300", 112),
    (0x2782, "AD104-400", 80),
    (0x2786, "AD104-250", 64),
    (0x2C05, "GB203-300", 96),
    // RTX 5060 Ti, as GPU-Z and CPU-Z name it on two cards here (MSI and ASUS).
    (0x2D04, "GB206-300", 48),
];

/// How much extra core voltage 100 % boost buys. Measured at ~60 mV on a 4070 Ti (1090 mV stock
/// curve top → 1150 mV observed). NVAPI exposes no way to query it.
pub(crate) const VOLTAGE_BOOST_HEADROOM_MV: i32 = 60;

/// How far above its hardware base a voltage rail may be driven, in mV.
///
/// 145 puts a 5070 Ti's rails at 1200 mV against a 1055 mV base — the figure the rail status
/// struct carries in a field that reads a flat 1200000 µV on both rails and does not move when the
/// configured ceiling does. Inference from an unlabelled offset, not a documented maximum (the
/// driver has accepted 1280 mV before clamping). Deliberately more travel than air cooling can use:
/// the reason to offer it is water and LN2. Headroom over each card's own base, not an absolute.
pub(crate) const VOLTAGE_RAIL_HEADROOM_MV: i32 = 145;

/// Fallback floor for the clock range, used only when the driver reports none. A 5070 Ti reports
/// 180 MHz and accepts it, so this is what a card that answers nothing gets.
pub(crate) const MIN_LOCKABLE_MHZ: i32 = 210;

/// Highest domain type id worth asking the frequency counter about; 31 is the top one any card has
/// answered.
pub(crate) const MAX_DOMAIN_TYPE: i32 = 31;

/// One card's memory chip temperature state between samples.
#[derive(Debug, Default)]
pub(crate) struct MemoryChipState {
    /// GDDR6X or GDDR7, the memory whose chips report through these registers. Read once.
    pub(super) supported: bool,
    /// True once the register readings have been confirmed against the card's public reading
    /// (Blackwell edge check, or memory-junction agreement on Ada/Ampere GDDR6X).
    pub(super) confirmed: bool,
    /// Which partitions answer; empty until one does, and looked for again until then.
    pub(super) layout: crate::private::MemoryLayout,
    /// Whether a back-of-board chip has ever read differently from its front one.
    pub(super) backs_differ: bool,
}

/// Which mask strategy worked for `SetClockBoostTable` on a GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MaskKind {
    CurveMask,
    Mask103,
    ActiveDeltas,
    FullMask,
}

/// The NVIDIA backend. See the module docs.
pub struct NvidiaBackend {
    gpus: Vec<GpuHandle>,
    devices: Vec<GpuDevice>,
    caps_cache: HashMap<usize, GpuCapabilities>,
    thermal_mask: HashMap<usize, u32>,
    /// Cached `read_rail_mask` per GPU so telemetry and rail reads skip `VOLT_RAILS_GET_INFO`.
    rail_mask: HashMap<usize, u32>,
    /// Winning `(POWER_SHAPES index, channel bitmask)` per GPU so telemetry skips rejected layouts.
    power_rail_probe: HashMap<usize, Option<(usize, u32)>>,
    /// Which NVAPI cooler interface (`Legacy` vs `Client`) each GPU responds to.
    cooler_api: HashMap<usize, crate::wrapper::CoolerApiKind>,
    /// Whether this card's hot spot is read from the Blackwell register: true once the edge check
    /// has passed, false for a card that is not an RTX 50, absent while still unconfirmed. See
    /// `telemetry::blackwell_hotspot`.
    blackwell_hotspot_map: HashMap<usize, bool>,
    /// Per card, what the memory chip temperatures need between samples. See
    /// `telemetry::memory_chip_sensors`.
    memory_chips: HashMap<usize, MemoryChipState>,
    /// The default power limit per GPU in watts (NaN when NVML has none), read once: the
    /// denominator of the power percentage. See `nvml::default_power_limit_watts`.
    tdp_watts: HashMap<usize, f64>,
    initialized: bool,

    /// How the voltage cap is currently being held, for the UI and diagnostics.
    voltage_lock_mechanism: String,
    /// Each card's clock lock and voltage-cap mechanism, as this process wrote them.
    clock_locks: HashMap<usize, ClockLock>,

    nvml_index: HashMap<usize, i32>,
    /// Which power-limit payload shape this driver accepts; -1 = not yet determined.
    power_strategy: i32,

    // V/F curve state. The C# kept one of each per backend; these are per GPU so a mixed multi-GPU
    // box does not reuse one card's mask on another (same values on a single GPU).
    curve_mask: HashMap<usize, [u32; 4]>,
    curve_layout: HashMap<usize, (usize, u32)>,
    /// The delta-write recipe (mask kind, entry flag) this driver honours, found by probing.
    write_recipe: HashMap<usize, (MaskKind, Option<i32>)>,
    extra_domain_types: HashMap<usize, Vec<i32>>,
    /// The cards EnableOverclockedPStates has been sent to, once each. The C# kept one flag for the
    /// backend, so on a machine with two cards the second never got it.
    oc_enabled: Vec<GpuHandle>,
}

/// One card's clock lock and voltage-cap mechanism, as this process wrote them. Per card: kept once
/// for the backend, a clock range on one card made a voltage cap on the other refuse its NVML
/// fallback ("held by the clock range"), and an NVML cap on one was read back as the other's.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ClockLock {
    /// Clock cap applied through NVML, in MHz; 0 when none. Tracked because NVML has no getter.
    nvml_cap_mhz: i32,
    nvml_cap_voltage_mv: i32,
    /// The NVAPI boost-lock recipe this card's driver honours, found by probing; `None` = not yet.
    lock_recipe: Option<i32>,
    /// Set once NVML has held a cap: this card's private lock is unverifiable, so stop asking.
    prefer_nvml: bool,
    /// The clock window the user asked for, so the voltage cap knows not to fight it. Remembered
    /// rather than read back: NVML will not report a lock (GetClock answers NOT_SUPPORTED for every
    /// application-clock id, and the event reasons read zero either way — measured). A display
    /// driver reset clears the lock underneath us; `forget_lock_across_driver_reset` handles that.
    min_mhz: i32,
    max_mhz: i32,
    /// NVML session the window was written in; a change means the driver was reset.
    epoch: i32,
}

impl Default for NvidiaBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl NvidiaBackend {
    pub fn new() -> Self {
        NvidiaBackend {
            gpus: Vec::new(),
            devices: Vec::new(),
            caps_cache: HashMap::new(),
            thermal_mask: HashMap::new(),
            rail_mask: HashMap::new(),
            power_rail_probe: HashMap::new(),
            cooler_api: HashMap::new(),
            blackwell_hotspot_map: HashMap::new(),
            memory_chips: HashMap::new(),
            tdp_watts: HashMap::new(),
            initialized: false,
            voltage_lock_mechanism: "none".into(),
            clock_locks: HashMap::new(),
            nvml_index: HashMap::new(),
            power_strategy: -1,
            curve_mask: HashMap::new(),
            curve_layout: HashMap::new(),
            write_recipe: HashMap::new(),
            extra_domain_types: HashMap::new(),
            oc_enabled: Vec::new(),
        }
    }

    /// `gpu`'s clock lock record, created empty on first use.
    fn clock_lock(&mut self, gpu: usize) -> &mut ClockLock {
        self.clock_locks.entry(gpu).or_default()
    }

    /// A copy of `gpu`'s clock lock record; empty for a card never written.
    fn clock_lock_of(&self, gpu: usize) -> ClockLock {
        self.clock_locks.get(&gpu).copied().unwrap_or_default()
    }

    /// Cached `read_rail_mask` per GPU (0 when the family is absent).
    pub(super) fn rail_mask_for(&mut self, gpu: usize, g: GpuHandle) -> u32 {
        *self.rail_mask.entry(gpu).or_insert_with(|| crate::private::read_rail_mask(g))
    }

    /// `Initialize`: NVAPI, the physical GPUs, and each one's identity. Read-only. Idempotent —
    /// the factory initialises while probing and the tuning service initialises again.
    fn initialize_impl(&mut self) -> Result<()> {
        if !self.devices.is_empty() {
            return Ok(());
        }
        if nvapi::initialize().is_err() {
            return Err(GpuError::new(
                "NVAPI could not be initialised. Is the NVIDIA driver installed and is this a 64-bit process?",
            ));
        }
        let gpus = match nvapi::enum_physical_gpus() {
            Ok(g) if !g.is_empty() => g,
            Ok(_) => {
                let _ = nvapi::unload();
                return Err(GpuError::new("NVAPI initialised but reported no NVIDIA GPUs."));
            }
            Err(e) => {
                let _ = nvapi::unload();
                return Err(e.into());
            }
        };
        let driver = wrapper::driver_text();

        self.devices.clear();
        for (i, &g) in gpus.iter().enumerate() {
            let pci_bus = nvapi::bus_id(g).ok().and_then(|b| u32::try_from(b).ok());
            let bus = match (pci_bus, nvapi::bus_slot_id(g)) {
                (Some(b), Ok(s)) => format!("PCI bus {b}, slot {s}"),
                _ => "PCI".into(),
            };
            let board_vendor = nvapi::pci_identifiers_checked(g)
                .ok()
                .flatten()
                .map(|p| GpuIdentity::board_vendor((p.sub_system_id & 0xFFFF) as i32))
                .unwrap_or_default();
            self.devices.push(GpuDevice {
                pci_bus,
                board_vendor,
                index: i,
                name: nvapi::full_name(g).unwrap_or_else(|_| "NVIDIA GPU".into()),
                vendor: "NVIDIA".into(),
                bus_id: bus,
                driver_version: driver.clone(),
                vram_megabytes: 0,
                bios_version: nvapi::bios_version_string(g).unwrap_or_default(),
            });
        }
        self.gpus = gpus;
        self.initialized = true;
        // Last, because finding a card's NVML index needs its handle and name in place.
        for i in 0..self.gpus.len() {
            let memory = wrapper::memory_info(self.gpus[i], self.nvml_index_for(i));
            self.devices[i].vram_megabytes = memory.map_or(0, |m| i64::from(m.dedicated_kb) / 1024);
        }
        Ok(())
    }

    /// `Gpu(index)`: the handle, or the C#'s "not initialised" / out-of-range failures.
    fn gpu(&self, index: usize) -> Result<GpuHandle> {
        if !self.initialized {
            return Err(GpuError::new("Backend not initialised."));
        }
        self.gpus.get(index).copied().ok_or_else(|| GpuError::new(format!("NVIDIA GPU index {index} is out of range.")))
    }

    /// GPU registers by offset, for the Linux helper; an op the driver refused reads `None`.
    pub fn read_registers(&mut self, gpu: usize, offsets: &[u32]) -> Result<Vec<Option<u32>>> {
        crate::private::read_registers(self.gpu(gpu)?, offsets)
            .map_err(|status| GpuError::new(format!("The driver refused a register read: status {status}.")))
    }

    fn device_name(&self, index: usize) -> &str {
        self.devices.get(index).map(|d| d.name.as_str()).unwrap_or("")
    }

    /// NVML enumerates by PCI bus and NVAPI does not, so on a multi-GPU box the ordinals disagree.
    /// Match on the PCI bus number: two cards of the same model share a name, and matching on that
    /// sent the second card's clock locks and reads to the first. The adapter name is the fallback
    /// when a bus number is missing, and the ordinal when that finds nothing either.
    fn nvml_index_for(&mut self, gpu: usize) -> i32 {
        if let Some(&cached) = self.nvml_index.get(&gpu) {
            return cached;
        }
        let nvml_names: Vec<(i32, String)> = (0..8).map_while(|i| nvml::device_name(i).map(|n| (i, n))).collect();
        let want_bus = self.gpu(gpu).ok().and_then(|g| nvapi::bus_id(g).ok()).and_then(|b| u32::try_from(b).ok());
        let by_bus =
            want_bus.and_then(|want| nvml_names.iter().map(|(i, _)| *i).find(|&i| nvml::pci_bus(i) == Some(want)));
        let resolved = by_bus.unwrap_or_else(|| {
            let want = self.device_name(gpu);
            nvml_names
                .iter()
                .find(|(_, name)| name.trim().eq_ignore_ascii_case(want.trim()))
                .map_or(gpu as i32, |(i, _)| *i)
        });
        self.nvml_index.insert(gpu, resolved);
        resolved
    }

    /// `ReadGraphicsInfo`.
    fn read_graphics_info_impl(&mut self, gpu: usize) -> Result<GpuGraphicsInfo> {
        let g = self.gpu(gpu)?;
        let device = self.devices.get(gpu).cloned().unwrap_or_default();
        let pci = nvapi::pci_identifiers_checked(g).ok().flatten();
        let device_id = pci.map(|p| p.external_device_id).unwrap_or(0);
        let part = NVIDIA_PARTS.iter().find(|p| p.0 == device_id);

        let cores = nvapi::gpu_core_count(g).map(|v| v as i32).unwrap_or(0);
        let mut rops = nvapi::rop_count(g).map(|v| v as i32).unwrap_or(0);
        if rops <= 0 {
            rops = part.map(|p| p.2).unwrap_or(0);
        }

        let code = match part {
            Some(p) => p.1.to_string(),
            None => nvapi::short_name(g).unwrap_or_default(),
        };
        let tmus = tmus_for(cores, &code);
        let memory_type = nvapi::ram_type(g).unwrap_or(0);
        let memory_maker = nvapi::ram_maker(g).unwrap_or(0);
        let bus_width = nvapi::ram_bus_width(g).unwrap_or(0);
        // The NVML index matched to this card: with two of the same model, the raw ordinal (which the
        // C# passed) can name the other one.
        let nvml_index = self.nvml_index_for(gpu);
        let pcie = nvml::pcie_link(nvml_index);
        let rebar = nvml::resizable_bar_enabled(nvml_index);
        let pci_address = nvml::pci_bus_address(nvml_index);
        let bios_version = if !device.bios_version.trim().is_empty() {
            device.bios_version.clone()
        } else {
            nvml::vbios_version(nvml_index).unwrap_or_default()
        };

        // The driver's base and boost clocks (types 1 and 2), MHz. They are the stock figures, not
        // moved by an applied offset: with +315 MHz on an RTX 5060 Ti they still read 2407 / 2572,
        // as GPU-Z's default clock does. NVAPI reports memory at half its transfer rate on every GDDR
        // generation here (14001 MHz for GDDR7 at 28 Gbps).
        let read_domain = |clocks: Option<&nvapi::ClockFrequencies>, domain: u32| {
            clocks
                .map(|c| c.clocks[domain as usize])
                .filter(|d| d.is_present != 0 && d.frequency_khz > 0)
                .map(|d| d.frequency_khz as f64 / 1000.0)
                .unwrap_or(0.0)
        };
        let base_clocks = nvapi::clock_frequencies(g, 1).ok();
        let boost_clocks = nvapi::clock_frequencies(g, 2).ok();
        let base_mhz = read_domain(base_clocks.as_deref(), caps::DOMAIN_GRAPHICS);
        let boost_mhz = read_domain(boost_clocks.as_deref(), caps::DOMAIN_GRAPHICS);
        let memory_mhz = read_domain(base_clocks.as_deref(), caps::DOMAIN_MEMORY);
        // The same once-read default limit the power percentage divides by.
        let tdp = *self.tdp_watts.entry(gpu).or_insert_with(|| nvml::default_power_limit_watts(nvml_index));

        let mut base = GpuGraphicsInfo::from_device(&device);
        base.bios_version = bios_version;
        if let Some(addr) = pci_address {
            base.bus_address = addr;
        }
        Ok(GpuGraphicsInfo {
            device_id: pci
                .map(|p| {
                    let vendor_device = (u32::from(p.external_device_id) << 16) | (p.device_id & 0xFFFF);
                    GpuIdentity::device_id_text(vendor_device, p.sub_system_id)
                })
                .unwrap_or_default(),
            clocks: GpuIdentity::clocks_text(base_mhz, boost_mhz),
            fill_rate: GpuIdentity::fill_rate_text(rops, tmus, boost_mhz),
            tdp: GpuIdentity::watts_text(tdp),
            bandwidth: GpuIdentity::bandwidth_text(memory_mhz * 2.0, bus_width),
            board_manufacturer: pci
                .map(|p| GpuIdentity::board_vendor((p.sub_system_id & 0xFFFF) as i32))
                .unwrap_or_default(),
            code_name: code.clone(),
            revision: pci.map(|p| format!("{:02X}", p.revision_id & 0xFF)).unwrap_or_default(),
            cores: if cores > 0 { cores.to_string() } else { String::new() },
            rops_tmus: if rops > 0 && tmus > 0 { format!("{rops} / {tmus}") } else { String::new() },
            technology: technology_for(&code).into(),
            memory_type: memory_type_label(memory_type),
            memory_vendor: memory_maker_label(memory_maker),
            bus_width: if bus_width > 0 { format!("{bus_width} bits") } else { String::new() },
            // The maximum generation (the link drops to Gen 1 at idle) but the negotiated width: NVML's
            // maximum width is not the link's, and says x16 for an RTX 5060 Ti (an x8 card) even in an
            // x4 slot. The width holds at idle, so the header stays stable.
            bus_interface: GpuIdentity::pcie_bus_interface(
                pcie.max_generation,
                if pcie.current_width > 0 { pcie.current_width } else { pcie.max_width },
                pcie.current_generation,
                pcie.current_width,
            ),
            resizable_bar: match rebar {
                Some(true) => "Enabled".into(),
                Some(false) => "Disabled".into(),
                None => String::new(),
            },
            ..base
        })
    }

    /// Names for the domains the driver only numbers. Checked against a 5070 Ti rather than
    /// trusted: a comparison monitor's figures and ours agree to ~2 MHz on each, and type 20 tracks
    /// the core under load as an L2 clock should. Type 31 reads a flat zero and nobody names it —
    /// a number with no name is more honest than a name with no evidence.
    pub fn domain_name(type_: i32) -> String {
        domain_name(type_)
    }

    /// See [`power_rail_name`].
    pub fn power_rail_name(index: i32, total: i32) -> String {
        power_rail_name(index, total)
    }
}

/// See [`NvidiaBackend::domain_name`].
pub fn domain_name(type_: i32) -> String {
    match type_ {
        3 => "HUBCLK".into(),
        6 => "DISPCLK".into(),
        20 => "L2CLK".into(),
        22 => "Reference clock".into(),
        _ => format!("Domain type {type_}"),
    }
}

/// What each power-monitor channel is, by position. The driver gives no names; these come from
/// matching all six currents at once against a comparison monitor on the same card under the same
/// load (board total 25.75 A to its 26.375, PCIe 0.58 to 0.585, ...). That monitor labelled three of
/// them only by the driver's identifier (Rail 218, 214, 212); they are named here by how the readings
/// add up, which held to 0.01 A on a 5070 Ti: total = PCIe slot + 218 (the power connector),
/// 214 = NVVDD input + 212 (the GPU's rails), total = 214 + Misc0. Positional, so only applied to a card
/// reporting exactly this many channels; anything else is numbered plainly.
pub fn power_rail_name(index: i32, total: i32) -> String {
    const KNOWN: [&str; 7] = [
        "Board total",
        "PCIe slot 12 V",
        "Power connector 12 V",
        "GPU rails (NVVDD + other)",
        "NVVDD input",
        "Other GPU rail input",
        "Misc0 input",
    ];
    if total == KNOWN.len() as i32 && index >= 0 && (index as usize) < KNOWN.len() {
        KNOWN[index as usize].into()
    } else {
        format!("Rail {index}")
    }
}

/// TMU count derived from CUDA cores using the architecture's cores-per-TMU ratio:
/// Ampere/Ada/Blackwell have 128 cores & 4 TMUs per SM (32:1); Turing/Pascal/Maxwell are 16:1;
/// Kepler is 12:1. Unrecognised families return 0 rather than guessing.
fn tmus_for(cores: i32, code: &str) -> i32 {
    if cores <= 0 {
        return 0;
    }
    let v = code.to_uppercase();
    if v.starts_with("GB") || v.starts_with("AD") || v.starts_with("GA") || v.starts_with("GH") {
        cores / 32
    } else if v.starts_with("TU") || v.starts_with("GP") || v.starts_with("GM") || v.starts_with("GV") {
        cores / 16
    } else if v.starts_with("GK") {
        cores / 12
    } else {
        0
    }
}

fn technology_for(code: &str) -> &'static str {
    let v = code.to_uppercase();
    if v.starts_with("GA100") {
        "7 nm"
    } else if v.starts_with("GB") || v.starts_with("AD") || v.starts_with("GH") {
        "4 nm"
    } else if v.starts_with("GA") {
        "8 nm"
    } else if v.starts_with("TU") || v.starts_with("GV") {
        "12 nm"
    } else {
        ""
    }
}

fn memory_type_label(code: u32) -> String {
    match code {
        14 => "GDDR6".into(),
        15 => "GDDR6X".into(),
        16 => "GDDR7".into(),
        1..=10 => nvapi::memory_type_name(code),
        0 => String::new(),
        _ => format!("Type {code}"),
    }
}

fn memory_maker_label(code: u32) -> String {
    match code {
        1 => "Samsung".into(),
        6 => "SK hynix".into(),
        10 => "Micron".into(),
        0 => String::new(),
        _ => format!("Maker {code}"),
    }
}

impl Drop for NvidiaBackend {
    /// `Dispose`: unload NVAPI if we initialised it, and NVML if it was ever loaded. Does NOT
    /// release a clock cap — deliberately, so a cap survives closing the app like nvidia-smi's.
    fn drop(&mut self) {
        if self.initialized {
            let _ = nvapi::unload();
            self.initialized = false;
        }
        nvml::try_shutdown();
    }
}

impl GpuBackend for NvidiaBackend {
    fn backend_name(&self) -> String {
        "NVIDIA (NVAPI)".into()
    }
    fn initialize(&mut self) -> Result<()> {
        self.initialize_impl()
    }
    fn devices(&self) -> &[GpuDevice] {
        &self.devices
    }
    fn read_graphics_info(&mut self, gpu: usize) -> GpuGraphicsInfo {
        self.read_graphics_info_impl(gpu).unwrap_or_default()
    }
    fn capabilities(&mut self, gpu: usize) -> Result<GpuCapabilities> {
        self.capabilities_impl(gpu)
    }
    fn read_telemetry(&mut self, gpu: usize) -> Result<GpuTelemetry> {
        self.read_telemetry_impl(gpu)
    }
    fn read_temperature_only(&mut self, gpu: usize) -> Result<GpuTelemetry> {
        self.read_temperature_only_impl(gpu)
    }
    fn read_compact_telemetry(&mut self, gpu: usize) -> Result<GpuTelemetry> {
        self.read_compact_telemetry_impl(gpu)
    }
    fn read_tuning_state(&mut self, gpu: usize) -> Result<GpuTuningState> {
        self.read_tuning_state_impl(gpu)
    }
    fn set_core_offset(&mut self, gpu: usize, offset_mhz: i32) -> Result<()> {
        self.set_clock_delta(gpu, set::DOMAIN_GRAPHICS, offset_mhz)
    }
    fn set_memory_offset(&mut self, gpu: usize, offset_mhz: i32) -> Result<()> {
        self.set_clock_delta(gpu, set::DOMAIN_MEMORY, offset_mhz)
    }
    fn set_power_limit(&mut self, gpu: usize, percent: i32) -> Result<()> {
        self.set_power_limit_impl(gpu, percent)
    }
    fn set_temp_limit(&mut self, gpu: usize, celsius: i32) -> Result<()> {
        self.set_temp_limit_impl(gpu, celsius)
    }
    fn set_voltage_boost(&mut self, gpu: usize, percent: i32) -> Result<()> {
        self.set_voltage_boost_impl(gpu, percent)
    }
    fn set_voltage_curve_offset(&mut self, gpu: usize, offset_mv: i32, extra_clock_mhz: i32) -> Result<()> {
        self.set_voltage_curve_offset_impl(gpu, offset_mv, extra_clock_mhz)
    }
    fn set_voltage_lock(&mut self, gpu: usize, target_mv: i32) -> Result<()> {
        self.set_voltage_lock_impl(gpu, target_mv)
    }
    fn read_voltage_lock_mv(&mut self, gpu: usize) -> i32 {
        self.read_voltage_lock_mv_impl(gpu)
    }
    fn voltage_lock_mechanism(&self) -> String {
        self.voltage_lock_mechanism.clone()
    }
    fn set_voltage_rail_max(&mut self, gpu: usize, millivolts: i32) -> Result<()> {
        self.set_rail_end(gpu, crate::private::RAIL_NVVDD, millivolts, set::NVVDD, false)
    }
    fn set_msvdd_rail_max(&mut self, gpu: usize, millivolts: i32) -> Result<()> {
        self.set_rail_end(gpu, crate::private::RAIL_MSVDD, millivolts, set::MSVDD, false)
    }
    fn set_voltage_rail_floor(&mut self, gpu: usize, millivolts: i32) -> Result<()> {
        self.set_rail_end(gpu, crate::private::RAIL_NVVDD, millivolts, set::NVVDD, true)
    }
    fn set_msvdd_rail_floor(&mut self, gpu: usize, millivolts: i32) -> Result<()> {
        self.set_rail_end(gpu, crate::private::RAIL_MSVDD, millivolts, set::MSVDD, true)
    }
    fn set_xbar_offset(&mut self, gpu: usize, offset_mhz: i32) -> Result<()> {
        self.set_domain(gpu, crate::private::SLOT_XBAR, offset_mhz, "XBAR")
    }
    fn set_sys_offset(&mut self, gpu: usize, offset_mhz: i32) -> Result<()> {
        self.set_domain(gpu, crate::private::SLOT_SYS, offset_mhz, "SYS")
    }
    fn set_video_offset(&mut self, gpu: usize, offset_mhz: i32) -> Result<()> {
        self.set_domain(gpu, crate::private::SLOT_VIDEO, offset_mhz, "video")
    }
    fn set_clock_range(&mut self, gpu: usize, min_mhz: i32, max_mhz: i32) -> Result<()> {
        self.set_clock_range_impl(gpu, min_mhz, max_mhz)
    }
    fn set_memory_lock(&mut self, gpu: usize, min_mhz: i32, max_mhz: i32) -> Result<()> {
        self.set_memory_lock_impl(gpu, min_mhz, max_mhz)
    }
    /// The clock a voltage cap holds the core to, from the live curve (see
    /// `voltage_cap_clock_mhz_impl`).
    fn voltage_cap_clock_mhz(&mut self, gpu: usize, cap_mv: i32) -> i32 {
        self.voltage_cap_clock_mhz_impl(gpu, cap_mv)
    }
    /// NVML reopens its session after a display-driver reset (`nvml::session_epoch`).
    fn driver_reset_count(&self) -> u64 {
        nvml::session_epoch().max(0) as u64
    }
    fn set_nvvdd_ocp_milliamps(&mut self, gpu: usize, milliamps: i32) -> Result<()> {
        self.write_ocp(gpu, crate::private::OCP_SLOT_NVVDD, milliamps, "NVVDD")
    }
    fn set_msvdd_ocp_milliamps(&mut self, gpu: usize, milliamps: i32) -> Result<()> {
        self.write_ocp(gpu, crate::private::OCP_SLOT_MSVDD, milliamps, "MSVDD")
    }
    fn measure_extra_clocks(&mut self, gpu: usize) -> BTreeMap<String, f64> {
        self.measure_extra_clocks_impl(gpu)
    }
    fn set_fan_speed(&mut self, gpu: usize, fan_index: i32, percent: i32) -> Result<()> {
        self.set_fan_speed_impl(gpu, fan_index, percent)
    }
    fn set_fan_auto(&mut self, gpu: usize) -> Result<()> {
        self.set_fan_auto_impl(gpu)
    }
    fn set_fan_curve(&mut self, _gpu: usize, _curve: &FanCurve) -> Result<()> {
        Err(GpuError::new("This backend has no hardware fan curve."))
    }
    fn reset_to_defaults(&mut self, gpu: usize) -> Result<()> {
        self.reset_to_defaults_impl(gpu)
    }
    fn diagnostics(&mut self, gpu: usize) -> String {
        self.diagnostics_impl(gpu)
    }
    fn read_vf_curve(&mut self, gpu: usize) -> Result<Vec<VfCurveSample>> {
        self.read_vf_curve_impl(gpu)
    }
    fn set_vf_curve_targets(&mut self, gpu: usize, targets: &[VfCurveSample]) -> Result<()> {
        self.set_vf_curve_targets_impl(gpu, targets)
    }
    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        Some(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        assert_eq!(domain_name(20), "L2CLK");
        assert_eq!(domain_name(22), "Reference clock");
        assert_eq!(domain_name(31), "Domain type 31");
        assert_eq!(power_rail_name(0, 7), "Board total");
        assert_eq!(power_rail_name(6, 7), "Misc0 input");
        assert_eq!(power_rail_name(2, 6), "Rail 2", "names are positional for exactly seven channels");
        assert_eq!(power_rail_name(-1, 7), "Rail -1");
    }

    #[test]
    fn identity_labels() {
        assert_eq!(technology_for("gb203-300"), "4 nm");
        assert_eq!(technology_for("GA100"), "7 nm");
        assert_eq!(technology_for("GA102"), "8 nm");
        assert_eq!(technology_for("TU104"), "12 nm");
        assert_eq!(technology_for(""), "");
        assert_eq!(tmus_for(7680, "AD104-400"), 240);
        assert_eq!(tmus_for(4352, "TU102"), 272);
        assert_eq!(tmus_for(2560, "GP104"), 160);
        assert_eq!(tmus_for(2880, "GK110"), 240);
        assert_eq!(tmus_for(1024, ""), 0);
        assert_eq!(memory_type_label(16), "GDDR7");
        assert_eq!(memory_type_label(15), "GDDR6X");
        assert_eq!(memory_type_label(14), "GDDR6");
        assert_eq!(memory_type_label(8), "GDDR5");
        assert_eq!(memory_type_label(12), "Type 12");
        assert_eq!(memory_type_label(0), "");
        assert_eq!(memory_maker_label(6), "SK hynix");
        assert_eq!(memory_maker_label(3), "Maker 3");
        assert_eq!(memory_maker_label(0), "");
        assert!(NVIDIA_PARTS.iter().any(|p| p.0 == 0x2C05 && p.1 == "GB203-300" && p.2 == 96));
    }

    #[test]
    fn uninitialised_backend_refuses_politely() {
        let mut b = NvidiaBackend::new();
        assert!(b.devices().is_empty());
        assert_eq!(b.capabilities(0).unwrap_err().message, "Backend not initialised.");
        assert!(b.read_temperature_only(0).is_err());
        assert_eq!(b.read_voltage_lock_mv(0), 0);
        assert_eq!(b.voltage_lock_mechanism(), "none");
        assert!(b.read_clock_domains(0).is_empty());
        assert!(b.measure_extra_clocks(0).is_empty());
        assert_eq!(b.read_graphics_info(0), GpuGraphicsInfo::default());
        assert!(b.as_any_mut().is_some_and(|a| a.downcast_mut::<NvidiaBackend>().is_some()));
    }
}
