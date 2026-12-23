# Native AMD telemetry

Roch GPU reads the installed AMD driver through ADL PMLog and ADLX. It does not
read HWiNFO shared memory, require HWiNFO, or load a third-party monitoring driver.
The telemetry path is read-only and does not apply tuning settings.

## Verified on this RX 9070 XT

PowerColor RX 9070 XT, AMD driver 26.3.1, vBIOS 023.008.000.068:

| Reading | Source | Example from a live idle sample |
|---|---|---|
| GPU / hotspot / memory junction | PMLog (ADLX fallback) | 30 / 30 / 30 °C |
| Core voltage | PMLog (ADLX fallback) | 749 mV |
| Core / memory clocks | PMLog (ADLX fallback) | 269 / 910 MHz |
| Board power | PMLog (ADLX fallback) | 34 W |
| Fan speed / duty | PMLog (ADLX fallback) | 1016 RPM / 31% |
| GPU / memory-controller utilization | PMLog | Supported |
| Dedicated VRAM used — newly working | ADL (ADLX fallback) | 292 MB |
| Shared GPU memory used — new | ADLX revision 2 | 67 MB |
| PCIe generation / lanes / maximum generation — new | PMLog | 5 / 16 / 5 (raw 4 / 16 / 5, see below) |

These are different acquisition times, not calibration comparisons to another
application. Existing temperature, voltage, power and clock channels are **not**
claimed as new sensors. The new memory readings replace the old unavailable/zero
allocation value; they are not copied from another monitoring application.

### PCIe link speed on RDNA 4

On this card PMLog sensor 40 (`ADL_PMLOG_BUS_SPEED`) is a zero-based speed index,
not the generation: with driver 26.10.2 on an X870 board it read 4 while the Link
Status register of the CPU's root port and of the card's own upstream switch port
both read 32 GT/s (PCIe 5.0), and HWiNFO 8.52 showed 32.0 GT/s. Sensor 41 is the
lane count as negotiated (2 at idle, where the card narrows its link, matching both
Link Status registers; 16 in the sample above), and sensor 58 the maximum generation
(5, matching Link Capabilities). Roch GPU adds one to sensor 40 on RDNA 4 (PCI device
0x75xx) only; other generations keep the raw value until measured the same way. The
GPU's own config space is no help here: behind the card's switch it always reports the
internal x16 link.

The header's PCIe Bus line puts the two together as GPU-Z does, "5.0 x16 @ 5.0 x2": the
maximum from sensor 58 and Windows' PCI properties for the GPU function (its Link Capabilities,
x16), then the live link from sensors 40 and 41. No AMD interface on this card reports the
full-power width: ADLX's IADLXGPU1 lane width is the same live x2, the Overdrive 5 and 6 activity
calls are refused, and the WDDM performance caps carry a placeholder. In a slot narrower than the
card, the live half under load is where that shows.

## Conditional support, not verified extra readings on this card

The mapper also supports native FCLK and SoC clocks, UVD/VCE/VCN clocks, core and
memory VRM temperatures, SoC temperature/VRM, GCD/MCD hotspots, liquid/intake and
bridge temperatures, SoC/memory voltage, core/SoC/ASIC watts, dGPU power limit and
throttling percentages. Rows appear only when the driver supplies valid readings.
ASIC watts are kept separate from total board watts. A supported-but-zero power
limit is hidden, not shown as a real zero-watt limit. Failed readings clear the
current value while preserving previously collected min/max/average statistics.

On this card the public PMLog interface does **not** expose FCLK, SoC clock, the
additional voltage rails or VRM temperatures. Streaming PMLog exposes the same
sensor subset. ADLX returns 12 supported metrics but no FCLK/SoC/effective clocks.
The legacy OD6 power APIs return errors or a zero placeholder; all seven ODN
temperature calls and ODN performance status return ADL_NOT_SUPPORTED (-8).
Those unsuccessful legacy probes are not added to the polling loop.

GPU effective clock and FCLK effective are **not implemented**. They must not be
estimated from GPU utilization or relabeled from ordinary clocks. Additional SMU
telemetry would require a separately verified RDNA4 access path; this change does
not install a kernel driver, disable security features or guess register offsets.

## Validation

`cargo xtask build` runs the Rust workspace tests, lint, build and simulated CLI checks.
Telemetry tests cover grouped insertion, late discovery, disappearing sensors,
deduplication, reset and striping. The hardware observations above were recorded
with the earlier C# build.

`RochGPU.exe diag` reports the merged native sample and ADLX availability.
`cargo xtask amd telemetry --adapter 0` is an optional native Rust read-only probe,
not a runtime dependency. It starts/stops only telemetry sampling. Add `--mock`
to test the command without AMD hardware.

## API references

### Additional Windows clock-provider check

The [RadeonMon implementation](https://github.com/amu2mod/RadeonMon/blob/main/src/adlx.cpp)
uses the same public ADLX GPU clock and VRAM clock metrics; it does not provide a
separate effective core, FCLK or SoC clock reader to integrate.
[Adrenalift](https://github.com/miklebel/adrenalift) documents richer telemetry
through an InpOut low-level helper in Advanced mode, but is closed source. Its
repository does not supply an auditable RDNA4 metrics reader. No helper driver was
installed and no security settings were changed during this check.

The telemetry UI now keeps one column heading fixed above the scrolling sensors,
uses right-aligned readings with subdued historical columns, and adds three live
summary cards. This is a UI improvement, not a claim of newly working clocks.

- [AMD ADL sensor identifiers](https://github.com/GPUOpen-LibrariesAndSDKs/display-library/blob/master/include/adl_defines.h)
- [AMD ADLX metric interfaces](https://github.com/GPUOpen-LibrariesAndSDKs/ADLX/blob/main/SDK/Include/IPerformanceMonitoring.h)
- [ADLX metrics revision 2](https://github.com/GPUOpen-LibrariesAndSDKs/ADLX/blob/main/SDK/Include/IPerformanceMonitoring2.h)
- [ADLX metrics revision 3](https://github.com/GPUOpen-LibrariesAndSDKs/ADLX/blob/main/SDK/Include/IPerformanceMonitoring3.h)

## Old drivers

One ADLX sample costs far more than a PMLog one: about 130 ms and 32–44 ms of CPU on a 7900 XT with driver
22.40.00.58, against 1.4 ms. So dedicated VRAM comes from `ADL2_Adapter_DedicatedVRAMUsage_Get`, which gives
the same number, and when only the intake temperature or shared memory is missing the last ADLX sample is kept
for 10 seconds.

On the RX 7900 series "Graphics thermal throttling" reads 0 while the hot spot is under 90 °C. An RX 7900 XT on driver 26.12.1 reports up to
81 % at idle with its hot spot at 40 °C, the same false alarm the [Linux backend](linux.md) leaves out.

ADLX's tables grow with each driver. The 22.40.00.58 launch driver of December 2022 ends
before the intake temperature, and asking it whether that is supported called whatever followed the
table: opening Telemetry closed the program. Entries past the end of a
table are now found and left out, checked on an RX 7900 XT with that driver.
