//! The NvAPIWrapper aggregation objects `NvApiBackend` leaned on, rebuilt on the raw calls in
//! [`crate::nvapi`]: `GPUCoolerInformation` (cooler list, set, restore — the choice between the legacy
//! cooler family and the RTX 20+ "client fan coolers" family), `GPUUsageInformation`'s domain list,
//! and the `PerformanceControl` views. Error behaviour follows the wrapper: a family answering
//! `NotSupported` falls through to the next one; any other status propagates.

use crate::nvapi::{self, FanCoolerControlEntry, GpuHandle, NOT_SUPPORTED, NvError, NvResult};
use crate::nvml;

/// The installed driver as one number, 61692 for 616.92, or 0 when nothing says. Linux's NVAPI has no
/// such call, so NVML's text answers there.
pub fn driver_number() -> u32 {
    nvapi::driver_version().ok().or_else(|| driver_number_of(&nvml::driver_version()?)).unwrap_or(0)
}

/// `616.92` is 61692, and so is a Linux build of it with a third part (`615.78.08` is 61578).
fn driver_number_of(text: &str) -> Option<u32> {
    let mut parts = text.split('.');
    let branch: u32 = parts.next()?.trim().parse().ok()?;
    let build: u32 = parts.next()?.trim().parse().ok()?;
    (build < 100).then(|| branch.checked_mul(100)?.checked_add(build)).flatten()
}

/// The installed driver as its maker writes it, or "unknown".
pub fn driver_text() -> String {
    match nvapi::driver_version() {
        Ok(v) => format!("{}.{:02}", v / 100, v % 100),
        Err(_) => nvml::driver_version().unwrap_or_else(|| "unknown".into()),
    }
}

/// VRAM figures: NVAPI's, or NVML's where NVAPI has no such call (Linux).
pub fn memory_info(h: GpuHandle, nvml_index: i32) -> Option<nvapi::MemoryInfo> {
    if let Ok(m) = nvapi::memory_info(h) {
        return Some(m);
    }
    let (total, used) = nvml::memory_bytes(nvml_index)?;
    let kb = |bytes: u64| u32::try_from(bytes / 1024).unwrap_or(u32::MAX);
    Some(nvapi::MemoryInfo {
        dedicated_kb: kb(total),
        available_dedicated_kb: kb(total),
        current_available_dedicated_kb: kb(total - used),
    })
}

/// CoolerPolicy.None / .Manual.
pub const POLICY_NONE: u32 = 0;
pub const POLICY_MANUAL: u32 = 1;
/// FanCoolersControlMode.Auto / .Manual.
const MODE_AUTO: u32 = 0;
const MODE_MANUAL: u32 = 1;

/// `GPUCooler`: the fields the backend reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Cooler {
    pub cooler_id: i32,
    pub current_level: i32,
    pub default_min_level: i32,
    pub default_max_level: i32,
    /// CoolerPolicy flags; the client-fan-coolers family only ever reports None or Manual.
    pub current_policy: u32,
    /// -1 when the legacy family's tach reading failed.
    pub current_rpm: i32,
}

fn is_not_supported_status(e: &NvError) -> bool {
    matches!(e, NvError::Api(s) if *s == NOT_SUPPORTED)
}

/// Which NVAPI cooler interface this GPU responds to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CoolerApiKind {
    #[default]
    Unknown,
    Legacy,
    Client,
}

/// Fast telemetry-only fan read: `(current_level %, current_rpm)` (`-1` when tach failed).
/// On RTX 20+ (`Client`) this makes one NVAPI call (`fan_coolers_status`) instead of four.
pub fn fan_status(h: GpuHandle, kind: &mut CoolerApiKind) -> NvResult<Vec<(i32, i32)>> {
    let read_legacy = || -> NvResult<Vec<(i32, i32)>> {
        let settings = nvapi::cooler_settings(h)?;
        let mut out = Vec::with_capacity(settings.len());
        for (i, s) in settings.iter().enumerate() {
            let mut rpm = -1;
            if i == 0 {
                match nvapi::tach_reading(h) {
                    Ok(v) => rpm = v as i32,
                    Err(NvError::Api(_)) => {}
                    Err(e) => return Err(e),
                }
            }
            out.push((s.current_level as i32, if i == 0 && rpm >= 0 { rpm } else { -1 }));
        }
        Ok(out)
    };
    let read_client = || -> NvResult<Vec<(i32, i32)>> {
        let status = nvapi::fan_coolers_status(h)?;
        Ok(status.iter().map(|st| (st.current_level as i32, st.current_rpm as i32)).collect())
    };
    match *kind {
        CoolerApiKind::Legacy => read_legacy(),
        CoolerApiKind::Client => read_client(),
        CoolerApiKind::Unknown => match read_legacy() {
            Ok(v) => {
                *kind = CoolerApiKind::Legacy;
                Ok(v)
            }
            Err(e) if is_not_supported_status(&e) => {
                let v = read_client()?;
                *kind = CoolerApiKind::Client;
                Ok(v)
            }
            Err(e) => Err(e),
        },
    }
}

/// Apply `(cooler_id, policy, level)` updates in one batched `set_fan_coolers_control` call on
/// RTX 20+ GPUs, or per-cooler `set_cooler_level` on legacy cards.
pub fn set_coolers_batch(
    h: GpuHandle,
    kind: &mut CoolerApiKind,
    updates: &[(i32, u32, Option<i32>)],
) -> Result<(), CoolerWriteError> {
    if updates.is_empty() {
        return Ok(());
    }
    if *kind != CoolerApiKind::Client {
        let mut legacy_ok = true;
        for &(cooler_id, policy, level) in updates {
            let lvl = level.unwrap_or(0).max(0) as u32;
            match nvapi::set_cooler_level(h, cooler_id as u32, policy, lvl) {
                Ok(()) => {}
                Err(e) if is_not_supported_status(&e) => {
                    legacy_ok = false;
                    break;
                }
                Err(e) => return Err(e.into()),
            }
        }
        if legacy_ok {
            *kind = CoolerApiKind::Legacy;
            return Ok(());
        }
    }
    let (entries, unknown) = nvapi::fan_coolers_control(h)?;
    let mut matched = 0usize;
    let updated: Vec<FanCoolerControlEntry> = entries
        .iter()
        .map(|e| {
            if let Some(&(_, policy, level)) = updates.iter().find(|&&(id, _, _)| id == e.cooler_id as i32) {
                matched += 1;
                let manual = policy == POLICY_MANUAL;
                let lvl = level.unwrap_or(0).max(0) as u32;
                FanCoolerControlEntry {
                    cooler_id: e.cooler_id,
                    level: if manual && level.is_some() { lvl } else { 0 },
                    control_mode: if manual { MODE_MANUAL } else { MODE_AUTO },
                    reserved: [0; 8],
                }
            } else {
                *e
            }
        })
        .collect();
    if matched == 0 {
        return Err(CoolerWriteError::InvalidCooler);
    }
    nvapi::set_fan_coolers_control(h, &updated, unknown)?;
    *kind = CoolerApiKind::Client;
    Ok(())
}

/// `GPUCoolerInformation.Coolers`.
///
/// The legacy family first (index = position, the first cooler carrying the tach reading), then the
/// client fan coolers (id from the driver). Both answering NotSupported is an `NvError::Api`
/// NotSupported, as the wrapper threw. Deviation: the wrapper threw `ArgumentException` when the
/// three fan-cooler lists disagreed on a cooler id; that surfaces here as a NotSupported error
/// instead, which every caller already treats as "no fans" rather than crashing.
pub fn coolers(h: GpuHandle) -> NvResult<Vec<Cooler>> {
    match nvapi::cooler_settings(h) {
        Ok(settings) => {
            let mut out = Vec::with_capacity(settings.len());
            for (i, s) in settings.iter().enumerate() {
                let mut rpm = -1;
                if i == 0 {
                    match nvapi::tach_reading(h) {
                        Ok(v) => rpm = v as i32,
                        Err(NvError::Api(_)) => {}
                        Err(e) => return Err(e),
                    }
                }
                out.push(Cooler {
                    cooler_id: i as i32,
                    current_level: s.current_level as i32,
                    default_min_level: s.default_min as i32,
                    default_max_level: s.default_max as i32,
                    current_policy: s.current_policy,
                    current_rpm: if i == 0 && rpm >= 0 { rpm } else { -1 },
                });
            }
            return Ok(out);
        }
        Err(e) if is_not_supported_status(&e) => {}
        Err(e) => return Err(e),
    }

    let fetch = || -> NvResult<Option<(Vec<_>, Vec<_>, Vec<FanCoolerControlEntry>)>> {
        let status = match nvapi::fan_coolers_status(h) {
            Ok(v) => v,
            Err(e) if is_not_supported_status(&e) => return Ok(None),
            Err(e) => return Err(e),
        };
        let info = match nvapi::fan_coolers_info(h) {
            Ok(v) => v,
            Err(e) if is_not_supported_status(&e) => return Ok(None),
            Err(e) => return Err(e),
        };
        let control = match nvapi::fan_coolers_control(h) {
            Ok(v) => v.0,
            Err(e) if is_not_supported_status(&e) => return Ok(None),
            Err(e) => return Err(e),
        };
        Ok(Some((status, info, control)))
    };
    let Some((status, info, control)) = fetch()? else { return Err(NvError::Api(NOT_SUPPORTED)) };

    let mut out = Vec::new();
    for (i, st) in status.iter().enumerate() {
        let (Some(inf), Some(ctl)) = (info.get(i), control.get(i)) else { continue };
        if inf.cooler_id != st.cooler_id || st.cooler_id != ctl.cooler_id {
            return Err(NvError::NotSupported("Passed arguments are meant to be for different coolers."));
        }
        out.push(Cooler {
            cooler_id: st.cooler_id as i32,
            current_level: st.current_level as i32,
            default_min_level: st.current_min as i32,
            default_max_level: st.current_max as i32,
            current_policy: if ctl.control_mode == MODE_MANUAL { POLICY_MANUAL } else { POLICY_NONE },
            current_rpm: st.current_rpm as i32,
        });
    }
    Ok(out)
}

/// Why a wrapper-level cooler write failed: a driver error, or a cooler id the card does not have
/// (`ArgumentException` in the wrapper).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoolerWriteError {
    Nv(NvError),
    InvalidCooler,
}

impl From<NvError> for CoolerWriteError {
    fn from(e: NvError) -> Self {
        CoolerWriteError::Nv(e)
    }
}

impl CoolerWriteError {
    pub const INVALID_COOLER: &'static str = "Invalid cooler identification number provided.";
}

/// `GPUCoolerInformation.SetCoolerSettings(coolerId, policy[, level])`. `level` is `None` for the
/// policy-only overload (which sends level 0 and, on the fan-coolers path, level 0 too).
pub fn set_cooler_settings(
    h: GpuHandle,
    cooler_id: i32,
    policy: u32,
    level: Option<i32>,
) -> Result<(), CoolerWriteError> {
    if !coolers(h)?.iter().any(|c| c.cooler_id == cooler_id) {
        return Err(CoolerWriteError::InvalidCooler);
    }
    let lvl = level.unwrap_or(0).max(0) as u32;
    match nvapi::set_cooler_level(h, cooler_id as u32, policy, lvl) {
        Ok(()) => return Ok(()),
        Err(e) if is_not_supported_status(&e) => {}
        Err(e) => return Err(e.into()),
    }
    let (entries, unknown) = nvapi::fan_coolers_control(h)?;
    let manual = policy == POLICY_MANUAL;
    let updated: Vec<FanCoolerControlEntry> = entries
        .iter()
        .map(|e| {
            if e.cooler_id as i32 == cooler_id {
                FanCoolerControlEntry {
                    cooler_id: e.cooler_id,
                    level: if manual && level.is_some() { lvl } else { 0 },
                    control_mode: if manual { MODE_MANUAL } else { MODE_AUTO },
                    reserved: [0; 8],
                }
            } else {
                *e
            }
        })
        .collect();
    nvapi::set_fan_coolers_control(h, &updated, unknown)?;
    Ok(())
}

/// `GPUCoolerInformation.RestoreCoolerSettingsToDefault()`: the legacy restore for every cooler,
/// else every fan-cooler entry back to Auto.
pub fn restore_coolers_to_default(h: GpuHandle) -> NvResult<()> {
    let ids: Vec<i32> = coolers(h)?.iter().map(|c| c.cooler_id).collect();
    let raw: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
    match nvapi::restore_cooler_settings(h, &raw) {
        Ok(()) => return Ok(()),
        Err(e) if is_not_supported_status(&e) => {}
        Err(e) => return Err(e),
    }
    let (entries, unknown) = nvapi::fan_coolers_control(h)?;
    let updated: Vec<FanCoolerControlEntry> = entries
        .iter()
        .map(|e| {
            if ids.contains(&(e.cooler_id as i32)) {
                FanCoolerControlEntry { cooler_id: e.cooler_id, level: 0, control_mode: MODE_AUTO, reserved: [0; 8] }
            } else {
                *e
            }
        })
        .collect();
    nvapi::set_fan_coolers_control(h, &updated, unknown)
}

/// UtilizationDomain values.
pub const UTIL_GPU: u32 = 0;
pub const UTIL_FRAME_BUFFER: u32 = 1;
pub const UTIL_VIDEO_ENGINE: u32 = 2;
pub const UTIL_BUS_INTERFACE: u32 = 3;

/// `GPUUsageInformation.UtilizationDomainsStatus`: `(domain, percent)` for each present, named
/// domain. DynamicPstatesInfoEx when it succeeds with dynamic pstates enabled, else GetUsages.
pub fn utilization_domains(h: GpuHandle) -> NvResult<Vec<(u32, i32)>> {
    if let Ok(d) = nvapi::dynamic_pstates(h)
        && d.flags & 1 != 0
    {
        return Ok(d
            .domains
            .iter()
            .enumerate()
            .filter(|(i, v)| *i as u32 <= UTIL_BUS_INTERFACE && v.is_present & 1 != 0)
            .map(|(i, v)| (i as u32, v.percentage as i32))
            .collect());
    }
    let u = nvapi::usages(h)?;
    Ok(u.entries
        .iter()
        .enumerate()
        .filter(|(i, v)| *i as u32 <= UTIL_BUS_INTERFACE && v.is_present > 0)
        .map(|(i, v)| (i as u32, v.percentage as i32))
        .collect())
}

/// The first `(domain, percent)` for `domain`, as `UsageInformation.GPU` & co.
pub fn domain_percent(domains: &[(u32, i32)], domain: u32) -> Option<i32> {
    domains.iter().find(|(d, _)| *d == domain).map(|(_, p)| *p)
}

/// `GPUPowerLimitInfo.*InPercent` / `GPUPowerLimitPolicy.PowerTargetInPercent`: PCM / 1000f, a
/// float in the wrapper — kept as f32 so `Math.Round` sees the same value.
pub fn pcm_percent(pcm: u32) -> f64 {
    (pcm as f32 / 1000f32) as f64
}

/// `GPUThermalLimitInfo` temperatures: the raw value shifted down by 8.
pub fn thermal_info_c(raw: i32) -> i32 {
    raw >> 8
}

#[cfg(test)]
mod tests {
    use super::*;
    use roch_core::util::round_even_i32;

    #[test]
    fn power_percent_rounding() {
        // 5070 Ti: 83333 / 100000 / 116667 PCM -> 83 / 100 / 117 %.
        assert_eq!(round_even_i32(pcm_percent(83_333)), 83);
        assert_eq!(round_even_i32(pcm_percent(100_000)), 100);
        assert_eq!(round_even_i32(pcm_percent(116_667)), 117);
        assert_eq!(thermal_info_c(83 << 8), 83);
    }

    #[test]
    fn a_driver_version_with_a_third_part_is_the_same_number() {
        assert_eq!(driver_number_of("616.92"), Some(61692));
        assert_eq!(driver_number_of("615.78.08"), Some(61578));
        assert_eq!(driver_number_of("580.05"), Some(58005));
        assert_eq!(driver_number_of("unknown"), None);
        assert_eq!(driver_number_of("615"), None);
    }

    #[test]
    fn domain_lookup() {
        let d = [(UTIL_GPU, 7), (UTIL_FRAME_BUFFER, 3)];
        assert_eq!(domain_percent(&d, UTIL_FRAME_BUFFER), Some(3));
        assert_eq!(domain_percent(&d, UTIL_BUS_INTERFACE), None);
    }
}
