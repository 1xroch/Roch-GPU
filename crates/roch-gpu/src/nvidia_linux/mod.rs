//! NVIDIA cards on Linux.
//!
//! NVIDIA's Linux driver ships the same NVAPI and NVML as its Windows one, so the backend is the same
//! ([`NvidiaBackend`]). What differs is who may use it: any user can read, but the driver takes a change,
//! and a read of the hot-spot and memory-chip registers, only from root. There is no file to hand over
//! as there is for an AMD card, and a window should not run as root on Wayland.
//!
//! So the window reads the card itself, and the privileged half is a small helper: this same program
//! started with [`HELPER_ARG`] through `pkexec`. The two talk over pipes, one request to a line
//! ([`protocol`]), and the helper checks each change against the card's own ranges however it is asked
//! ([`helper`]). `rochgpu setup` ([`install`]) lets it start without the password prompt. Roch CPU and
//! Roch Viewer reach their registers the same way.

pub mod helper;
pub mod install;
pub mod link;
pub mod protocol;

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, TryLockError};

use roch_core::{
    FanCurve, GpuBackend, GpuCapabilities, GpuDevice, GpuError, GpuGraphicsInfo, GpuTelemetry, GpuTuningState,
    Permission, Result, VfCurveSample,
};
use roch_nvidia::{ClockDomain, NvidiaBackend, private};

use link::Access;
use protocol::{Change, Reply, Request};

/// The argument that makes this program the privileged helper.
pub const HELPER_ARG: &str = "--nvidia-helper";

/// Whether this process may change the card itself.
pub fn is_root() -> bool {
    // /proc/self belongs to the effective user, and asking it needs no unsafe code.
    std::fs::metadata("/proc/self").is_ok_and(|m| std::os::unix::fs::MetadataExt::uid(&m) == 0)
}

/// The NVIDIA backend with its privileged half. Run as root it is the plain backend.
pub struct LinuxNvidia {
    local: NvidiaBackend,
    /// `None` for root, who needs no helper.
    access: Option<Arc<Mutex<Access>>>,
}

impl LinuxNvidia {
    pub fn new() -> Self {
        let access = (!is_root()).then(|| Arc::new(Mutex::new(Access::default())));
        LinuxNvidia { local: NvidiaBackend::new(), access }
    }

    /// The card's PCI bus, which is how the two processes name it: an index is each one's own.
    fn bus(&self, gpu: usize) -> Result<u32> {
        let device = self
            .local
            .devices()
            .get(gpu)
            .ok_or_else(|| GpuError::new(format!("NVIDIA GPU index {gpu} is out of range.")))?;
        device.pci_bus.ok_or_else(|| GpuError::new(format!("{} does not say which PCI bus it is on.", device.name)))
    }

    /// Make a change through the helper, asking for permission first if nothing has yet, or right here
    /// as root.
    fn change(
        &mut self,
        gpu: usize,
        change: Change,
        direct: impl FnOnce(&mut NvidiaBackend) -> Result<()>,
    ) -> Result<()> {
        let Some(access) = &self.access else { return direct(&mut self.local) };
        let bus = self.bus(gpu)?;
        match locked(access).ask(&Request::Change { bus, change }, true)? {
            Reply::Done => Ok(()),
            other => Err(unexpected(&other)),
        }
    }

    /// Ask a helper that is already running; `None` when there is none, so the caller answers itself.
    fn ask_running(&self, gpu: usize, request: impl FnOnce(u32) -> Request) -> Option<Reply> {
        let mut access = idle(self.access.as_ref()?)?;
        if !access.is_running() {
            return None;
        }
        access.ask(&request(self.bus(gpu).ok()?), false).ok()
    }

    pub fn read_clock_domains(&mut self, gpu: usize) -> Vec<ClockDomain> {
        self.local.read_clock_domains(gpu)
    }

    /// The driver's status for the write; 0 = accepted.
    pub fn set_clock_domain_offset(&mut self, gpu: usize, slot: i32, mhz: i32) -> Result<i32> {
        let Some(access) = &self.access else { return Ok(self.local.set_clock_domain_offset(gpu, slot, mhz)) };
        let bus = self.bus(gpu)?;
        match locked(access).ask(&Request::DomainOffset { bus, slot, mhz }, true)? {
            Reply::Status(status) => Ok(status),
            other => Err(unexpected(&other)),
        }
    }
}

fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The same for a reading, which does without the helper rather than wait behind a password prompt.
fn idle<T>(m: &Mutex<T>) -> Option<MutexGuard<'_, T>> {
    match m.try_lock() {
        Ok(guard) => Some(guard),
        Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    }
}

fn unexpected(reply: &Reply) -> GpuError {
    GpuError::new(format!("The NVIDIA helper gave an answer that does not fit the question ({reply:?})."))
}

impl Drop for LinuxNvidia {
    fn drop(&mut self) {
        if self.access.is_some() {
            private::set_register_reader(None);
        }
    }
}

impl GpuBackend for LinuxNvidia {
    fn backend_name(&self) -> String {
        self.local.backend_name()
    }

    fn initialize(&mut self) -> Result<()> {
        self.local.initialize()?;
        let Some(access) = &self.access else { return Ok(()) };
        // Set up, so it starts without a word: start it now, for the readings only root gets. Otherwise
        // the first change starts it, and that is when the password is asked for.
        if install::is_ready() {
            locked(access).start_quietly();
        }
        let access = access.clone();
        private::set_register_reader(Some(Arc::new(move |bus, offsets| {
            let mut access = idle(&access)?;
            if !access.is_running() {
                return None;
            }
            match access.ask(&Request::Registers { bus, offsets: offsets.to_vec() }, false) {
                Ok(Reply::Registers(values)) if values.len() == offsets.len() => Some(values),
                _ => None,
            }
        })));
        Ok(())
    }

    fn devices(&self) -> &[GpuDevice] {
        self.local.devices()
    }

    /// What stands between this card and its controls, in terms of what to do about it.
    fn notes(&mut self, _gpu: usize) -> Vec<String> {
        let Some(access) = &self.access else { return Vec::new() };
        let Some(access) = idle(access) else { return Vec::new() };
        if access.is_running() {
            return Vec::new();
        }
        let why = access.refusal().map_or_else(String::new, |r| format!("{r} "));
        vec![format!(
            "{why}Changing an NVIDIA card needs root, so the first change asks for your password, and the hot spot and \
             memory chip temperatures stay blank until then. Run `{}` once to stop it asking.",
            roch_amdgpu::sysfs::setup_command("")
        )]
    }

    fn read_graphics_info(&mut self, gpu: usize) -> GpuGraphicsInfo {
        self.local.read_graphics_info(gpu)
    }
    fn capabilities(&mut self, gpu: usize) -> Result<GpuCapabilities> {
        self.local.capabilities(gpu)
    }
    fn read_telemetry(&mut self, gpu: usize) -> Result<GpuTelemetry> {
        self.local.read_telemetry(gpu)
    }
    fn read_temperature_only(&mut self, gpu: usize) -> Result<GpuTelemetry> {
        self.local.read_temperature_only(gpu)
    }
    fn read_compact_telemetry(&mut self, gpu: usize) -> Result<GpuTelemetry> {
        self.local.read_compact_telemetry(gpu)
    }

    // The driver does not report a clock range or an NVML voltage cap back, so whoever wrote it is the
    // one that knows: the helper, once it runs.
    fn read_tuning_state(&mut self, gpu: usize) -> Result<GpuTuningState> {
        match self.ask_running(gpu, |bus| Request::TuningState { bus }) {
            Some(Reply::TuningState(state)) => Ok(*state),
            _ => self.local.read_tuning_state(gpu),
        }
    }
    fn read_voltage_lock_mv(&mut self, gpu: usize) -> i32 {
        match self.ask_running(gpu, |bus| Request::VoltageLock { bus }) {
            Some(Reply::VoltageLock { millivolts, .. }) => millivolts,
            _ => self.local.read_voltage_lock_mv(gpu),
        }
    }
    fn voltage_lock_mechanism(&self) -> String {
        match self.ask_running(0, |bus| Request::VoltageLock { bus }) {
            Some(Reply::VoltageLock { mechanism, .. }) => mechanism,
            _ => self.local.voltage_lock_mechanism(),
        }
    }
    fn voltage_cap_clock_mhz(&mut self, gpu: usize, cap_mv: i32) -> i32 {
        self.local.voltage_cap_clock_mhz(gpu, cap_mv)
    }
    fn driver_reset_count(&self) -> u64 {
        self.local.driver_reset_count()
    }
    fn measure_extra_clocks(&mut self, gpu: usize) -> BTreeMap<String, f64> {
        self.local.measure_extra_clocks(gpu)
    }
    fn diagnostics(&mut self, gpu: usize) -> String {
        self.local.diagnostics(gpu)
    }
    fn read_vf_curve(&mut self, gpu: usize) -> Result<Vec<VfCurveSample>> {
        self.local.read_vf_curve(gpu)
    }

    fn set_core_offset(&mut self, gpu: usize, v: i32) -> Result<()> {
        self.change(gpu, Change::CoreOffset(v), |b| b.set_core_offset(gpu, v))
    }
    fn set_memory_offset(&mut self, gpu: usize, v: i32) -> Result<()> {
        self.change(gpu, Change::MemoryOffset(v), |b| b.set_memory_offset(gpu, v))
    }
    fn set_power_limit(&mut self, gpu: usize, v: i32) -> Result<()> {
        self.change(gpu, Change::PowerLimit(v), |b| b.set_power_limit(gpu, v))
    }
    fn set_temp_limit(&mut self, gpu: usize, v: i32) -> Result<()> {
        self.change(gpu, Change::TempLimit(v), |b| b.set_temp_limit(gpu, v))
    }
    fn set_voltage_boost(&mut self, gpu: usize, v: i32) -> Result<()> {
        self.change(gpu, Change::VoltageBoost(v), |b| b.set_voltage_boost(gpu, v))
    }
    fn set_voltage_curve_offset(&mut self, gpu: usize, offset_mv: i32, extra_clock_mhz: i32) -> Result<()> {
        self.change(gpu, Change::VoltageCurveOffset { offset_mv, extra_clock_mhz }, |b| {
            b.set_voltage_curve_offset(gpu, offset_mv, extra_clock_mhz)
        })
    }
    fn set_voltage_lock(&mut self, gpu: usize, v: i32) -> Result<()> {
        self.change(gpu, Change::VoltageLock(v), |b| b.set_voltage_lock(gpu, v))
    }
    fn set_voltage_rail_max(&mut self, gpu: usize, v: i32) -> Result<()> {
        self.change(gpu, Change::NvvddMax(v), |b| b.set_voltage_rail_max(gpu, v))
    }
    fn set_msvdd_rail_max(&mut self, gpu: usize, v: i32) -> Result<()> {
        self.change(gpu, Change::MsvddMax(v), |b| b.set_msvdd_rail_max(gpu, v))
    }
    fn set_voltage_rail_floor(&mut self, gpu: usize, v: i32) -> Result<()> {
        self.change(gpu, Change::NvvddFloor(v), |b| b.set_voltage_rail_floor(gpu, v))
    }
    fn set_msvdd_rail_floor(&mut self, gpu: usize, v: i32) -> Result<()> {
        self.change(gpu, Change::MsvddFloor(v), |b| b.set_msvdd_rail_floor(gpu, v))
    }
    fn set_xbar_offset(&mut self, gpu: usize, v: i32) -> Result<()> {
        self.change(gpu, Change::XbarOffset(v), |b| b.set_xbar_offset(gpu, v))
    }
    fn set_sys_offset(&mut self, gpu: usize, v: i32) -> Result<()> {
        self.change(gpu, Change::SysOffset(v), |b| b.set_sys_offset(gpu, v))
    }
    fn set_video_offset(&mut self, gpu: usize, v: i32) -> Result<()> {
        self.change(gpu, Change::VideoOffset(v), |b| b.set_video_offset(gpu, v))
    }
    fn set_clock_range(&mut self, gpu: usize, min_mhz: i32, max_mhz: i32) -> Result<()> {
        self.change(gpu, Change::ClockRange { min_mhz, max_mhz }, |b| b.set_clock_range(gpu, min_mhz, max_mhz))
    }
    fn set_memory_lock(&mut self, gpu: usize, min_mhz: i32, max_mhz: i32) -> Result<()> {
        self.change(gpu, Change::MemoryLock { min_mhz, max_mhz }, |b| b.set_memory_lock(gpu, min_mhz, max_mhz))
    }
    fn set_nvvdd_ocp_milliamps(&mut self, gpu: usize, v: i32) -> Result<()> {
        self.change(gpu, Change::NvvddOcp(v), |b| b.set_nvvdd_ocp_milliamps(gpu, v))
    }
    fn set_msvdd_ocp_milliamps(&mut self, gpu: usize, v: i32) -> Result<()> {
        self.change(gpu, Change::MsvddOcp(v), |b| b.set_msvdd_ocp_milliamps(gpu, v))
    }
    fn set_fan_speed(&mut self, gpu: usize, fan: i32, percent: i32) -> Result<()> {
        self.change(gpu, Change::FanSpeed { fan, percent }, |b| b.set_fan_speed(gpu, fan, percent))
    }
    fn set_fan_auto(&mut self, gpu: usize) -> Result<()> {
        self.change(gpu, Change::FanAuto, |b| b.set_fan_auto(gpu))
    }
    fn release_fans(&mut self, gpu: usize) -> Result<()> {
        // No helper, no change this run made: closing the window is no time to ask for a password.
        if self.access.as_ref().is_some_and(|a| !locked(a).is_running()) {
            return Err(GpuError::new("Nothing was changed, so there is nothing to put back."));
        }
        self.set_fan_auto(gpu)
    }
    fn permission(&self) -> Option<Permission> {
        let access = self.access.clone()?;
        Some(Arc::new(move || locked(&access).allow()))
    }
    fn set_fan_curve(&mut self, gpu: usize, curve: &FanCurve) -> Result<()> {
        self.local.set_fan_curve(gpu, curve) // refused: the card has no hardware curve
    }
    fn reset_to_defaults(&mut self, gpu: usize) -> Result<()> {
        self.change(gpu, Change::Reset, |b| b.reset_to_defaults(gpu))
    }
    fn set_vf_curve_targets(&mut self, gpu: usize, targets: &[VfCurveSample]) -> Result<()> {
        self.change(gpu, Change::VfTargets(targets.to_vec()), |b| b.set_vf_curve_targets(gpu, targets))
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        Some(self)
    }
}
