//! Read-only ADLX performance metrics, loaded from the installed AMD driver (amdadlx64.dll).
//!
//! ADLX is a C++ interface library with C-compatible vtables: every object pointer points at a
//! vtable pointer, and methods are called by slot index. IADLXInterface puts Acquire at slot 0,
//! Release at slot 1 and QueryInterface (by wide-string interface name) at slot 2.

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::null_mut;
use std::time::{Duration, Instant};

use roch_core::native::{self, Library};

const DLL: &str = "amdadlx64.dll";

type QueryFullVersion = unsafe extern "C" fn(version: *mut u64) -> i32;
type InitializeWithCallerAdl = unsafe extern "C" fn(
    version: u64,
    system: *mut *mut c_void,
    mapping: *mut *mut c_void,
    context: *mut c_void,
    free: FreeMemory,
) -> i32;
type Terminate = unsafe extern "C" fn() -> i32;
type FreeMemory = unsafe extern "system" fn(buffer: *mut *mut c_void);

type GetObject = unsafe extern "system" fn(this: *mut c_void, value: *mut *mut c_void) -> i32;
type MapGpu = unsafe extern "system" fn(this: *mut c_void, adapter: i32, value: *mut *mut c_void) -> i32;
type GpuObject = unsafe extern "system" fn(this: *mut c_void, gpu: *mut c_void, value: *mut *mut c_void) -> i32;
type Query = unsafe extern "system" fn(this: *mut c_void, iid: *const u16, value: *mut *mut c_void) -> i32;
type GetInt = unsafe extern "system" fn(this: *mut c_void, value: *mut i32) -> i32;
type GetDouble = unsafe extern "system" fn(this: *mut c_void, value: *mut f64) -> i32;
type GetBool = unsafe extern "system" fn(this: *mut c_void, value: *mut u8) -> i32;
type ReleaseObject = unsafe extern "system" fn(this: *mut c_void) -> i32;

/// The free callback ADLX calls for buffers ADL handed it: `buffer` points at the pointer to free,
/// which is then cleared. Those buffers came from our ADL allocator (CoTaskMem).
unsafe extern "system" fn free_memory(buffer: *mut *mut c_void) {
    if buffer.is_null() {
        return;
    }
    // SAFETY: ADLX passes the address of a pointer it received from ADL's allocator.
    unsafe {
        crate::adl::co_free(*buffer);
        *buffer = null_mut();
    }
}

/// Method `index` of the vtable behind `obj`.
///
/// # Safety
/// `obj` must be a live ADLX interface pointer whose vtable has at least `index + 1` entries, and
/// `F` must be that method's exact signature.
unsafe fn slot<F: Copy>(obj: *mut c_void, index: usize) -> F {
    debug_assert_eq!(size_of::<F>(), size_of::<*const c_void>());
    unsafe {
        let vtable = *(obj as *const *const *const c_void);
        let f = *vtable.add(index);
        std::mem::transmute_copy::<*const c_void, F>(&f)
    }
}

/// How many methods the vtable behind `obj` has, counting at most `limit`.
///
/// AMD has lengthened published interfaces without renaming them: the intake temperature joined
/// IADLXGPUMetricsSupport after ADLX 1.0.4, whose table (the RX 7900 launch driver, 22.40) stops
/// at slot 22. Calling slot 24 there jumped into the next object's data and took the process down.
/// A method points at executable code; what follows a table is its neighbour's type information,
/// which does not.
///
/// # Safety
/// `obj` must be a live ADLX interface pointer.
#[cfg(windows)]
unsafe fn method_count(obj: *mut c_void, limit: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEMORY_BASIC_INFORMATION, PAGE_EXECUTE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY,
        VirtualQuery,
    };
    const EXECUTABLE: u32 = PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
    unsafe {
        let vtable = *(obj as *const *const *const c_void);
        (0..limit)
            .take_while(|&index| {
                let mut region: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
                let size = size_of::<MEMORY_BASIC_INFORMATION>();
                VirtualQuery(*vtable.add(index), &mut region, size) == size && region.Protect & EXECUTABLE != 0
            })
            .count()
    }
}

#[cfg(not(windows))]
unsafe fn method_count(_obj: *mut c_void, limit: usize) -> usize {
    limit
}

/// Release a refcounted interface (slot 1). Null is a no-op.
fn release(obj: *mut c_void) {
    if !obj.is_null() {
        // SAFETY: every pointer passed here was returned by ADLX as an IADLXInterface.
        unsafe { slot::<ReleaseObject>(obj, 1)(obj) };
    }
}

/// ADLX_RESULT: OK, ALREADY_ENABLED and ALREADY_INITIALIZED all count as success.
fn ok(rc: i32) -> bool {
    (0..=2).contains(&rc)
}

/// NUL-terminated UTF-16 for an interface name.
#[cfg(test)]
fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Compile-time NUL-terminated UTF-16 for an ASCII interface identifier.
const fn wide_ascii<const N: usize>(bytes: &[u8]) -> [u16; N] {
    let mut out = [0u16; N];
    let mut i = 0;
    while i < bytes.len() {
        out[i] = bytes[i] as u16;
        i += 1;
    }
    out
}

const IID_METRICS_1: [u16; 17] = wide_ascii(b"IADLXGPUMetrics1");
const IID_METRICS_2: [u16; 17] = wide_ascii(b"IADLXGPUMetrics2");
const IID_METRICS_3: [u16; 17] = wide_ascii(b"IADLXGPUMetrics3");
const IID_SUPPORT_1: [u16; 24] = wide_ascii(b"IADLXGPUMetricsSupport1");
const IID_SUPPORT_2: [u16; 24] = wide_ascii(b"IADLXGPUMetricsSupport2");
const IID_SUPPORT_3: [u16; 24] = wide_ascii(b"IADLXGPUMetricsSupport3");

const METRIC_IIDS: [&[u16]; 3] = [&IID_METRICS_1, &IID_METRICS_2, &IID_METRICS_3];
const SUPPORT_IIDS: [&[u16]; 3] = [&IID_SUPPORT_1, &IID_SUPPORT_2, &IID_SUPPORT_3];

/// Cached per-adapter ADLX GPU handle and static supported-metric bitmask.
struct CachedAdapter {
    gpu: *mut c_void,
    supported_mask: u32,
}

/// One ADLX metric: where its value and its support flag live in the vtables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Metric {
    pub key: &'static str,
    pub label: &'static str,
    pub unit: &'static str,
    /// Slot of the getter on IADLXGPUMetrics[revision].
    pub value_slot: usize,
    /// Slot of the IsSupported… getter on IADLXGPUMetricsSupport[revision].
    pub support_slot: usize,
    /// Getter writes an `adlx_int` rather than an `adlx_double`.
    pub integer: bool,
    /// 0 for the base interfaces, n for IADLXGPUMetrics{n} / IADLXGPUMetricsSupport{n}.
    pub revision: i32,
}

const fn m(
    key: &'static str,
    label: &'static str,
    unit: &'static str,
    value_slot: usize,
    support_slot: usize,
    integer: bool,
    revision: i32,
) -> Metric {
    Metric { key, label, unit, value_slot, support_slot, integer, revision }
}

/// How old a sample taken only for slow metrics may get.
const SLOW_REFRESH: Duration = Duration::from_secs(10);

/// Owns the ADLX runtime once initialised against the backend's ADL context.
pub struct AdlxTelemetry {
    lib: Option<Library>,
    terminate: Option<Terminate>,
    system: *mut c_void,
    mapping: *mut c_void,
    performance: *mut c_void,
    adapters: HashMap<i32, Option<CachedAdapter>>,
    /// The last sample of an adapter that only needed [`Self::SLOW`] metrics, and when.
    slow: HashMap<i32, (Instant, u32, HashMap<&'static str, f64>)>,
    attempted: bool,
    owns_runtime: bool,
    disposed: bool,
    /// Last outcome, shown in diagnostics.
    pub status: String,
}

// SAFETY: the ADLX interface pointers are not thread-affine; every use goes through `&mut self`,
// which the backend's single caller lock serialises.
unsafe impl Send for AdlxTelemetry {}

impl Default for AdlxTelemetry {
    fn default() -> Self {
        Self::new()
    }
}

impl AdlxTelemetry {
    /// "vram" in a mask over [`Self::METRICS`].
    pub const VRAM: u32 = 1 << 8;
    /// "intake" and "shared": slow to change, and nothing else reports them.
    const SLOW: u32 = 1 << 10 | 1 << 12;

    /// Slots and types follow AMD's IPerformanceMonitoring[2,3].h C vtables.
    pub const METRICS: [Metric; 14] = [
        m("usage", "GPU utilization", "%", 4, 3, false, 0),
        m("core", "GPU clock", "MHz", 5, 4, true, 0),
        m("memoryclock", "Memory clock", "MHz", 6, 5, true, 0),
        m("temperature", "GPU temperature", "°C", 7, 6, false, 0),
        m("hotspot", "Hot spot", "°C", 8, 7, false, 0),
        m("power", "GPU power (ADLX)", "W", 9, 8, false, 0),
        m("board", "Board power", "W", 10, 9, false, 0),
        m("fan", "Fan speed", "RPM", 11, 10, true, 0),
        m("vram", "Dedicated VRAM used", "MB", 12, 11, true, 0),
        m("voltage", "GPU voltage", "mV", 13, 12, true, 0),
        m("intake", "Intake temperature", "°C", 14, 24, false, 0),
        m("memorytemp", "Memory junction", "°C", 15, 25, false, 1),
        m("shared", "Shared GPU memory used", "MB", 18, 31, true, 2),
        m("fanduty", "Fan duty", "%", 19, 33, true, 3),
    ];

    pub fn new() -> Self {
        Self {
            lib: None,
            terminate: None,
            system: null_mut(),
            mapping: null_mut(),
            performance: null_mut(),
            adapters: HashMap::new(),
            slow: HashMap::new(),
            attempted: false,
            owns_runtime: false,
            disposed: false,
            status: "ADLX not sampled".into(),
        }
    }

    /// First call only: load the runtime and initialise it on the caller's ADL context.
    fn start(&mut self, context: *mut c_void) {
        let lib = match native::load_system32(DLL) {
            Ok(lib) => lib,
            Err(_) => {
                self.status = "ADLX library not installed".into();
                return;
            }
        };
        // SAFETY: signatures from ADLX's ADLXHelper (ADLX.h C exports, cdecl).
        let query_version = unsafe { native::optional_symbol::<QueryFullVersion>(&lib, "ADLXQueryFullVersion") };
        let initialize =
            unsafe { native::optional_symbol::<InitializeWithCallerAdl>(&lib, "ADLXInitializeWithCallerAdl") };
        self.terminate = unsafe { native::optional_symbol::<Terminate>(&lib, "ADLXTerminate") };
        // Kept loaded for the life of this instance: the runtime and every vtable live in it.
        self.lib = Some(lib);
        let Some(query_version) = query_version else {
            self.status = "ADLX driver interface unavailable".into();
            return;
        };
        let mut version = 0u64;
        // SAFETY: out-pointer to a local.
        let rc = unsafe { query_version(&mut version) };
        if !ok(rc) {
            self.status = format!("ADLX version query: {rc}");
            return;
        }
        let Some(initialize) = initialize else {
            self.status = "ADLX driver interface unavailable".into();
            return;
        };
        // SAFETY: out-pointers to our fields; `context` is the backend's live ADL context, and
        // `free_memory` is a plain fn so it outlives the runtime.
        let rc = unsafe { initialize(version, &mut self.system, &mut self.mapping, context, free_memory) };
        self.owns_runtime = rc == 0;
        if !ok(rc) || self.system.is_null() || self.mapping.is_null() {
            self.status = format!("ADLX initialization: {rc}");
            return;
        }
        // IADLXSystem::GetPerformanceMonitoringServices.
        // SAFETY: `system` is a live IADLXSystem.
        let rc = unsafe { slot::<GetObject>(self.system, 9)(self.system, &mut self.performance) };
        self.status = format!("ADLX performance service: {rc}");
        if !ok(rc) {
            self.performance = null_mut();
        }
    }

    /// Resolve and cache the ADLX GPU handle and static support bitmask for `adapter`.
    fn adapter_cache(&mut self, adapter: i32) -> Option<(*mut c_void, u32)> {
        if let Some(entry) = self.adapters.get(&adapter) {
            return entry.as_ref().map(|c| (c.gpu, c.supported_mask));
        }
        let mut gpu = null_mut();
        let mut support = null_mut();
        let mut acquired: Vec<*mut c_void> = Vec::new();
        let mut mask = 0u32;
        let mut ok_probe = false;
        // SAFETY: `self.mapping` and `self.performance` are live ADLX interfaces.
        unsafe {
            'probe: {
                // IADLMapping::GetADLXGPUFromAdlAdapterIndex
                if !ok(slot::<MapGpu>(self.mapping, 1)(self.mapping, adapter, &mut gpu)) || gpu.is_null() {
                    self.status = "ADLX adapter mapping unavailable".into();
                    break 'probe;
                }
                // IADLXPerformanceMonitoringServices::GetSupportedGPUMetrics
                if !ok(slot::<GpuObject>(self.performance, 21)(self.performance, gpu, &mut support))
                    || support.is_null()
                {
                    self.status = "ADLX support query unavailable".into();
                    break 'probe;
                }
                let mut support_ifaces: [*mut c_void; 4] = [support, null_mut(), null_mut(), null_mut()];
                for (rev, iid) in SUPPORT_IIDS.iter().enumerate() {
                    let mut si = null_mut();
                    if ok(slot::<Query>(support, 2)(support, iid.as_ptr(), &mut si)) && !si.is_null() {
                        support_ifaces[rev + 1] = si;
                        acquired.push(si);
                    }
                }
                let methods = support_ifaces.map(|si| if si.is_null() { 0 } else { method_count(si, 40) });
                for (idx, d) in Self::METRICS.iter().enumerate() {
                    let si = support_ifaces[d.revision as usize];
                    if si.is_null() || d.support_slot >= methods[d.revision as usize] {
                        continue;
                    }
                    let mut enabled = 0u8;
                    if ok(slot::<GetBool>(si, d.support_slot)(si, &mut enabled)) && enabled != 0 {
                        mask |= 1u32 << idx;
                    }
                }
                ok_probe = true;
            }
        }
        for ptr in acquired {
            release(ptr);
        }
        release(support);
        if ok_probe {
            self.adapters.insert(adapter, Some(CachedAdapter { gpu, supported_mask: mask }));
            Some((gpu, mask))
        } else {
            release(gpu);
            self.adapters.insert(adapter, None);
            None
        }
    }

    /// Current metrics for one ADL adapter, keyed by [`Metric::key`]. Empty when ADLX is missing
    /// or anything along the way fails; [`status`](Self::status) says why.
    pub fn read(&mut self, context: *mut c_void, adapter: i32) -> HashMap<&'static str, f64> {
        self.read_needed(context, adapter, u32::MAX)
    }

    /// Like [`Self::read`], querying only the metrics whose bit in `needed_mask` is set (and
    /// skipping ADLX completely when none of the needed metrics are supported by this adapter).
    pub fn read_needed(&mut self, context: *mut c_void, adapter: i32, needed_mask: u32) -> HashMap<&'static str, f64> {
        let mut readings = HashMap::new();
        if self.disposed {
            return readings;
        }
        if !self.attempted {
            self.attempted = true;
            self.start(context);
        }
        if self.performance.is_null() {
            return readings;
        }

        let Some((gpu, supported_mask)) = self.adapter_cache(adapter) else {
            return readings;
        };
        let active_mask = supported_mask & needed_mask;
        if active_mask == 0 {
            self.status = "ADLX: 0 additional metrics needed".into();
            return readings;
        }
        // A sample costs the same whatever is taken from it, so what barely moves waits for
        // SLOW_REFRESH unless something else is being read anyway.
        let slow_only = active_mask & !Self::SLOW == 0;
        if slow_only
            && let Some((taken, mask, last)) = self.slow.get(&adapter)
            && *mask == active_mask
            && taken.elapsed() < SLOW_REFRESH
        {
            return last.clone();
        }

        let mut metrics = null_mut();
        let mut acquired: Vec<*mut c_void> = Vec::new();
        // SAFETY: `gpu` and `self.performance` are live ADLX interfaces; each slot matches the C vtable.
        unsafe {
            'body: {
                // IADLXPerformanceMonitoringServices::GetCurrentGPUMetrics
                if !ok(slot::<GpuObject>(self.performance, 18)(self.performance, gpu, &mut metrics))
                    || metrics.is_null()
                {
                    self.status = "ADLX current metrics unavailable".into();
                    break 'body;
                }
                let mut rev_needed = [false; 4];
                for (idx, d) in Self::METRICS.iter().enumerate() {
                    if active_mask & (1u32 << idx) != 0 {
                        rev_needed[d.revision as usize] = true;
                    }
                }
                let mut metric_ifaces: [*mut c_void; 4] = [metrics, null_mut(), null_mut(), null_mut()];
                for (rev, iid) in METRIC_IIDS.iter().enumerate() {
                    if !rev_needed[rev + 1] {
                        continue;
                    }
                    let mut mi = null_mut();
                    if ok(slot::<Query>(metrics, 2)(metrics, iid.as_ptr(), &mut mi)) && !mi.is_null() {
                        metric_ifaces[rev + 1] = mi;
                        acquired.push(mi);
                    }
                }
                for (idx, d) in Self::METRICS.iter().enumerate() {
                    if active_mask & (1u32 << idx) == 0 {
                        continue;
                    }
                    let mi = metric_ifaces[d.revision as usize];
                    if mi.is_null() {
                        continue;
                    }
                    let (rc, value) = if d.integer {
                        let mut v = 0i32;
                        let rc = slot::<GetInt>(mi, d.value_slot)(mi, &mut v);
                        (rc, v as f64)
                    } else {
                        let mut v = 0f64;
                        let rc = slot::<GetDouble>(mi, d.value_slot)(mi, &mut v);
                        (rc, v)
                    };
                    if ok(rc) && value.is_finite() && value >= 0.0 {
                        readings.insert(d.key, value);
                    }
                }
                self.status = format!("ADLX: {} live metrics", readings.len());
            }
        }
        for ptr in acquired {
            release(ptr);
        }
        release(metrics);
        // A sample that failed is asked for again next time.
        if slow_only && !readings.is_empty() {
            self.slow.insert(adapter, (Instant::now(), active_mask, readings.clone()));
        }
        readings
    }

    /// Release cached adapter handles, the performance service, and shut the runtime down if this
    /// instance started it. Permanent: a disposed instance never samples again.
    pub fn dispose(&mut self) {
        if self.disposed {
            return;
        }
        self.disposed = true;
        for (_, cached) in self.adapters.drain() {
            if let Some(c) = cached {
                release(c.gpu);
            }
        }
        release(self.performance);
        self.performance = null_mut();
        // IADLXSystem and IADLMapping are runtime-owned (no Acquire/Release slots).
        if self.owns_runtime
            && let Some(terminate) = self.terminate
        {
            // SAFETY: the runtime was initialised by this instance and the library is still loaded.
            unsafe { terminate() };
        }
        self.system = null_mut();
        self.mapping = null_mut();
    }
}

impl Drop for AdlxTelemetry {
    fn drop(&mut self) {
        self.dispose();
        // Never unloaded (as with P/Invoke): runtime threads may outlive ADLXTerminate.
        if let Some(lib) = self.lib.take() {
            std::mem::forget(lib);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn success_codes() {
        assert!(ok(0) && ok(1) && ok(2));
        assert!(!ok(-1) && !ok(3));
    }

    #[cfg(windows)]
    #[test]
    fn a_method_table_ends_at_its_first_entry_that_is_not_code() {
        static DATA: u64 = 0;
        let code = success_codes as fn() as *const c_void;
        let table = [code, code, code, (&raw const DATA).cast::<c_void>(), code];
        let object = table.as_ptr();
        // SAFETY: laid out as an interface pointer: a pointer to a pointer to the table.
        let count = |limit| unsafe { method_count((&raw const object).cast_mut().cast::<c_void>(), limit) };
        assert_eq!(count(5), 3);
        assert_eq!(count(2), 2);
    }

    #[test]
    fn the_vram_and_slow_masks_name_the_right_metrics() {
        let named = |mask: u32| -> Vec<&str> {
            let metrics = AdlxTelemetry::METRICS.iter().enumerate();
            metrics.filter(|(i, _)| mask & (1 << i) != 0).map(|(_, m)| m.key).collect()
        };
        assert_eq!(named(AdlxTelemetry::VRAM), ["vram"]);
        assert_eq!(named(AdlxTelemetry::SLOW), ["intake", "shared"]);
    }

    #[test]
    fn wide_is_nul_terminated() {
        assert_eq!(wide("IA"), vec![b'I' as u16, b'A' as u16, 0]);
    }

    #[test]
    fn disposed_never_samples() {
        let mut t = AdlxTelemetry::new();
        t.dispose();
        assert!(t.read(null_mut(), 0).is_empty());
        assert_eq!(t.status, "ADLX not sampled");
    }

    #[test]
    fn revisions_are_queried_interfaces() {
        assert!(AdlxTelemetry::METRICS.iter().all(|m| (0..=3).contains(&m.revision)));
    }
}
