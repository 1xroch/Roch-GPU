//! Pure mapping of supported driver samples into [`GpuTelemetry`]; never substitutes zero for a
//! missing sensor.

use std::collections::HashMap;

use roch_core::{GpuTelemetry, SupplementalSensor};

/// One extra PMLog sensor shown as a supplemental reading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sensor {
    pub id: i32,
    pub name: &'static str,
    pub unit: &'static str,
    /// Zero is a placeholder for "not reported" on this sensor, not a real reading.
    pub positive_only: bool,
}

const fn s(id: i32, name: &'static str, unit: &'static str) -> Sensor {
    Sensor { id, name, unit, positive_only: false }
}

const fn p(id: i32, name: &'static str, unit: &'static str) -> Sensor {
    Sensor { id, name, unit, positive_only: true }
}

/// "Graphics thermal throttling" in [`AmdTelemetryMapper::ADDITIONAL`].
const GRAPHICS_THERMAL_THROTTLING: i32 = 52;
/// PCI device of the RX 7900 series (Navi 31).
const NAVI_31: i32 = 0x744C;
/// The hot spot from which an RX 7900's thermal throttling is believed: 20 °C under the 110 °C it
/// is held to, a limit its driver keeps locked.
const THERMAL_THROTTLING_FROM_C: f64 = 90.0;

/// Namespace for the AMD telemetry mapping (`AmdTelemetryMapper` in the original).
pub struct AmdTelemetryMapper;

impl AmdTelemetryMapper {
    /// AMD adl_defines.h ADL_PMLOG_SENSORS. Reserved, CPU/APU and undocumented-unit fields are
    /// deliberately excluded. Clocks are MHz, voltage mV, power W.
    pub const ADDITIONAL: [Sensor; 33] = [
        s(10, "Core VRM", "°C"),
        s(11, "Memory VRM", "°C"),
        s(24, "SoC VRM", "°C"),
        s(25, "Memory VRM 0", "°C"),
        s(26, "Memory VRM 1", "°C"),
        s(12, "Liquid", "°C"),
        s(13, "PCIe bridge", "°C"),
        s(28, "Graphics die", "°C"),
        s(29, "SoC", "°C"),
        s(42, "Liquid 0", "°C"),
        s(43, "Liquid 1", "°C"),
        s(50, "GCD hot spot", "°C"),
        s(51, "MCD hot spot", "°C"),
        p(16, "SoC voltage", "mV"),
        p(22, "Memory voltage", "mV"),
        s(4, "UVD clock 1", "MHz"),
        s(5, "UVD clock 2", "MHz"),
        s(6, "VCE clock", "MHz"),
        s(7, "VCN clock", "MHz"),
        s(36, "VCN1 clock 1", "MHz"),
        s(37, "VCN1 clock 2", "MHz"),
        s(30, "Graphics core power", "W"),
        s(17, "SoC power", "W"),
        p(49, "dGPU power limit", "W"),
        s(52, "Graphics thermal throttling", "%"),
        s(53, "Memory thermal throttling", "%"),
        s(54, "VRM thermal throttling", "%"),
        s(55, "Power throttling", "%"),
        s(56, "Current throttling", "%"),
        s(57, "Voltage throttling", "%"),
        p(40, "PCIe link generation", "gen"),
        p(41, "PCIe link width", "lanes"),
        p(58, "PCIe maximum generation", "gen"),
    ];

    /// Whether a card reports ADL_PMLOG_BUS_SPEED (sensor 40) as a zero-based speed index rather
    /// than the PCIe generation: true for RDNA 4 (Navi 4x, PCI device 0x75xx).
    ///
    /// Measured on an RX 9070 XT (Navi 48, driver 26.10.2, X870 board): sensor 40 read 4 while the
    /// Link Status register of both the CPU's root port and the card's own upstream switch port
    /// read 32 GT/s, PCIe 5.0, at idle and again a minute later. Sensor 41 read 2 against a
    /// negotiated width of x2 on both (the card narrows its link at idle), and sensor 58 read 5
    /// against a Link Capabilities of 5.0, so only sensor 40 is offset. Other generations are left
    /// as they were: nothing here was measured on them.
    pub fn bus_speed_is_zero_based(device_id: i32) -> bool {
        device_id & 0xFF00 == 0x7500
    }

    /// Turn sensor 40 into the PCIe generation where the card reports it zero-based. Called on the
    /// raw sample, before [`Self::map`], so every reader of `adl:40` sees a generation.
    pub fn normalize_bus_speed(pm: &mut HashMap<i32, f64>, device_id: i32) {
        if Self::bus_speed_is_zero_based(device_id)
            && let Some(speed) = pm.get_mut(&40)
            && speed.is_finite()
            && *speed >= 0.0
        {
            *speed += 1.0;
        }
    }

    /// Read an RX 7900's thermal throttling as none while its hot spot is well under the limit. An
    /// RX 7900 XT on driver 26.12.1 reports up to 81 % at idle with its hot spot at 40 °C. Called on
    /// the raw sample, before [`Self::map`]. Nothing was measured on other cards, so theirs is left.
    pub fn discard_false_throttling(pm: &mut HashMap<i32, f64>, device_id: i32) {
        let cool = pm.get(&27).is_some_and(|&hot_spot| hot_spot < THERMAL_THROTTLING_FROM_C);
        if device_id == NAVI_31
            && cool
            && let Some(percent) = pm.get_mut(&GRAPHICS_THERMAL_THROTTLING)
        {
            *percent = 0.0;
        }
    }

    /// The value, or NaN when it is not a believable reading for `unit`: non-finite, negative,
    /// zero where zero means "not reported", above 256 °C or above 100 %.
    pub fn valid(value: f64, unit: &str, positive_only: bool) -> f64 {
        if !value.is_finite() || value < 0.0 || (positive_only && value == 0.0) {
            return f64::NAN;
        }
        if (unit == "°C" && value > 256.0) || (unit == "%" && value > 100.0) {
            return f64::NAN;
        }
        value
    }

    /// Bitmask over [`crate::adlx::AdlxTelemetry::METRICS`] of metrics still needed after `pm`:
    /// PMLog always wins where it returns a valid reading, so ADLX can skip those getters.
    pub(crate) fn adlx_needed_mask(pm: &HashMap<i32, f64>) -> u32 {
        let missing = |id: i32, unit: &str, positive: bool| {
            !pm.get(&id).is_some_and(|&v| Self::valid(v, unit, positive).is_finite())
        };
        // Indices match `AdlxTelemetry::METRICS`.
        let mut mask = (1u32 << 8) | (1u32 << 12); // "vram" and "shared" have no PMLog source
        for (bit, id, unit, positive) in [
            (0, 19, "%", false),   // usage
            (1, 1, "MHz", false),  // core
            (2, 2, "MHz", false),  // memoryclock
            (3, 8, "°C", false),   // temperature
            (4, 27, "°C", false),  // hotspot
            (5, 23, "W", false),   // power (ASIC)
            (6, 73, "W", false),   // board
            (7, 14, "RPM", false), // fan
            (9, 21, "mV", true),   // voltage
            (10, 74, "°C", false), // intake
            (11, 9, "°C", false),  // memorytemp
            (13, 15, "%", false),  // fanduty
        ] {
            if missing(id, unit, positive) {
                mask |= 1u32 << bit;
            }
        }
        mask
    }

    /// Build a sample from PMLog readings (by sensor id) and ADLX readings (by metric key).
    /// PMLog wins; ADLX fills in what PMLog does not report.
    pub fn map(pm: &HashMap<i32, f64>, adlx: &HashMap<&'static str, f64>) -> GpuTelemetry {
        let pv = |id: i32| pm.get(&id).copied().unwrap_or(f64::NAN);
        let av = |key: &str| adlx.get(key).copied().unwrap_or(f64::NAN);
        let read = |id: i32, key: &str, unit: &str, positive: bool| {
            let v = Self::valid(pv(id), unit, positive);
            if v.is_finite() { v } else { Self::valid(av(key), unit, positive) }
        };

        let mut extra = Vec::new();
        for d in &Self::ADDITIONAL {
            let value = Self::valid(pv(d.id), d.unit, d.positive_only);
            if value.is_finite() {
                extra.push(SupplementalSensor::new(format!("adl:{}", d.id), d.name, d.unit, value));
            }
        }
        let mut push_extra = |key: &str, name: &str, unit: &str, value: f64| {
            let value = Self::valid(value, unit, false);
            if value.is_finite() {
                extra.push(SupplementalSensor::new(key, name, unit, value));
            }
        };
        push_extra("amd:asic", "GPU ASIC power", "W", read(23, "power", "W", false));
        push_extra("amd:intake", "Intake", "°C", read(74, "intake", "°C", false));
        push_extra("adlx:shared", "Shared GPU memory used", "MB", av("shared"));

        let fan = read(14, "fan", "RPM", false);
        let duty = read(15, "fanduty", "%", false);
        GpuTelemetry {
            core_clock_mhz: read(1, "core", "MHz", false),
            memory_clock_mhz: read(2, "memoryclock", "MHz", false),
            fabric_clock_mhz: Self::valid(pv(44), "MHz", false),
            soc_clock_mhz: Self::valid(pv(3), "MHz", false),
            temperature_c: read(8, "temperature", "°C", false),
            hot_spot_c: read(27, "hotspot", "°C", false),
            memory_temperature_c: read(9, "memorytemp", "°C", false),
            voltage_mv: read(21, "voltage", "mV", true),
            // ASIC power is NOT board draw. Keep separate even when board power is missing.
            power_watts: read(73, "board", "W", false),
            power_percent: f64::NAN,
            gpu_load_percent: read(19, "usage", "%", false),
            memory_load_percent: Self::valid(pv(20), "%", false),
            memory_used_mb: Self::valid(av("vram"), "MB", false),
            fan_rpm: fan,
            fan_percent: duty,
            fan_rpms: vec![fan],
            fan_percents: vec![duty],
            supplemental_sensors: extra,
            ..GpuTelemetry::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adlx::AdlxTelemetry;
    use std::collections::HashSet;

    fn single<'a>(t: &'a GpuTelemetry, key: &str) -> &'a SupplementalSensor {
        let hits: Vec<_> = t.supplemental_sensors.iter().filter(|s| s.key == key).collect();
        assert_eq!(hits.len(), 1, "exactly one {key}");
        hits[0]
    }

    #[test]
    fn thermal_throttling_is_not_believed_on_a_cool_rx_7900() {
        let throttling = |device_id, hot_spot: Option<f64>| {
            let mut pm = HashMap::from([(52, 81.0), (55, 7.0)]);
            pm.extend(hot_spot.map(|celsius| (27, celsius)));
            AmdTelemetryMapper::discard_false_throttling(&mut pm, device_id);
            assert_eq!(pm[&55], 7.0, "the power figure is left alone");
            pm[&52]
        };
        assert_eq!(throttling(NAVI_31, Some(40.0)), 0.0);
        assert_eq!(throttling(NAVI_31, Some(105.0)), 81.0);
        assert_eq!(throttling(NAVI_31, None), 81.0, "nothing to judge it by");
        assert_eq!(throttling(0x7550, Some(40.0)), 81.0, "not measured on another card");
    }

    fn pm_sample() -> HashMap<i32, f64> {
        [
            (1, 2500.0),
            (3, 1371.0),
            (44, 2401.0),
            (10, 43.0),
            (16, 940.0),
            (17, 12.0),
            (23, 70.0),
            (49, 0.0),
            (73, 100.0),
            (14, 0.0),
            (15, 0.0),
            (40, 4.0),
            (41, 16.0),
        ]
        .into_iter()
        .collect()
    }

    fn adlx_sample() -> HashMap<&'static str, f64> {
        [
            ("core", 2400.0),
            ("temperature", 32.0),
            ("vram", 292.0),
            ("shared", 91.0),
            ("board", 99.0),
            ("power", 69.0),
            ("intake", 27.0),
        ]
        .into_iter()
        .collect()
    }

    #[test]
    fn missing_values_are_not_fake_zeros() {
        let missing = AmdTelemetryMapper::map(&HashMap::new(), &HashMap::new());
        assert!(missing.core_clock_mhz.is_nan());
        assert!(missing.voltage_mv.is_nan());
        assert!(missing.power_watts.is_nan());
        assert!(missing.memory_used_mb.is_nan());
        // unsupported AMD extras hidden
        assert!(missing.supplemental_sensors.is_empty());
    }

    #[test]
    fn mapped_sample() {
        let m = AmdTelemetryMapper::map(&pm_sample(), &adlx_sample());
        assert_eq!(m.core_clock_mhz, 2500.0, "PMLog sample preferred");
        assert_eq!(m.temperature_c, 32.0, "ADLX temperature fallback");
        assert_eq!(m.fabric_clock_mhz, 2401.0, "native FCLK");
        assert_eq!(m.soc_clock_mhz, 1371.0, "native SoC clock");
        assert_eq!(m.memory_used_mb, 292.0, "ADLX VRAM allocation");
        assert_eq!(m.power_watts, 100.0, "native board watts");
        assert!(m.fan_rpm == 0.0 && m.fan_percent == 0.0, "real fan stop remains zero");
        assert!(!m.supplemental_sensors.iter().any(|s| s.key == "adl:49"), "zero power limit placeholder hidden");
        assert_eq!(single(&m, "adl:16").value, 940.0, "SoC voltage units mV");
        assert_eq!(single(&m, "adl:10").value, 43.0, "native VRM temperature");
        assert_eq!(single(&m, "adlx:shared").value, 91.0, "ADLX shared memory");
        assert_eq!(m.supplemental_sensors.iter().filter(|s| s.key == "amd:asic").count(), 1, "ASIC deduplicated");
        assert!(
            !m.supplemental_sensors.iter().any(|s| matches!(s.key.as_str(), "adlx:core" | "adlx:board" | "adlx:vram")),
            "base ADLX readings not duplicated as extras"
        );
    }

    #[test]
    fn asic_watts_never_mislabeled_board_watts() {
        let pm: HashMap<i32, f64> = [(23, 70.0)].into_iter().collect();
        let t = AmdTelemetryMapper::map(&pm, &HashMap::new());
        assert!(t.power_watts.is_nan());
        assert_eq!(t.supplemental_sensors.len(), 1);
        assert_eq!(t.supplemental_sensors[0].value, 70.0);
    }

    #[test]
    fn adlx_fallback_when_pmlog_fails() {
        let t = AmdTelemetryMapper::map(&HashMap::new(), &adlx_sample());
        assert_eq!(t.core_clock_mhz, 2400.0, "ADLX works when PMLog fails");
        assert!(t.fabric_clock_mhz.is_nan(), "fallback does not fabricate FCLK");
    }

    #[test]
    fn rdna4_bus_speed_index_becomes_the_generation() {
        // The RX 9070 XT's idle sample against its root port's Link Status: 32 GT/s at x2.
        let mut pm: HashMap<i32, f64> = [(40, 4.0), (41, 2.0), (58, 5.0)].into_iter().collect();
        AmdTelemetryMapper::normalize_bus_speed(&mut pm, 0x7550);
        let t = AmdTelemetryMapper::map(&pm, &HashMap::new());
        assert_eq!(single(&t, "adl:40").value, 5.0, "PCIe 5.0, not 4.0");
        assert_eq!(single(&t, "adl:41").value, 2.0, "width untouched");
        assert_eq!(single(&t, "adl:58").value, 5.0, "maximum untouched");
        // Navi 44 shares the interface; RDNA 3 (Navi 31, 0x744C) and anything unknown keep theirs.
        assert!(AmdTelemetryMapper::bus_speed_is_zero_based(0x7590));
        for device in [0x744C, 0x73BF, 0] {
            let mut pm: HashMap<i32, f64> = [(40, 4.0)].into_iter().collect();
            AmdTelemetryMapper::normalize_bus_speed(&mut pm, device);
            assert_eq!(pm[&40], 4.0, "{device:#x}");
        }
        // A missing or unbelievable reading is not invented or nudged into range.
        let mut pm: HashMap<i32, f64> = [(40, f64::NAN)].into_iter().collect();
        AmdTelemetryMapper::normalize_bus_speed(&mut pm, 0x7550);
        assert!(pm[&40].is_nan());
        let mut pm = HashMap::new();
        AmdTelemetryMapper::normalize_bus_speed(&mut pm, 0x7550);
        assert!(pm.is_empty());
    }

    #[test]
    fn invalid_sensor_values_rejected() {
        assert!(AmdTelemetryMapper::valid(f64::INFINITY, "W", false).is_nan());
        assert!(AmdTelemetryMapper::valid(-1.0, "MHz", false).is_nan());
        assert!(AmdTelemetryMapper::valid(54000.0, "°C", false).is_nan());
        assert!(AmdTelemetryMapper::valid(101.0, "%", false).is_nan());
        assert!(AmdTelemetryMapper::valid(0.0, "W", true).is_nan());
        assert_eq!(AmdTelemetryMapper::valid(0.0, "W", false), 0.0);
    }

    #[test]
    fn sensor_ids_and_adlx_keys_unique() {
        let ids: HashSet<_> = AmdTelemetryMapper::ADDITIONAL.iter().map(|s| s.id).collect();
        assert_eq!(ids.len(), AmdTelemetryMapper::ADDITIONAL.len());
        let keys: HashSet<_> = AdlxTelemetry::METRICS.iter().map(|m| m.key).collect();
        assert_eq!(keys.len(), AdlxTelemetry::METRICS.len());
    }
}
