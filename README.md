<img src="assets/logo.svg" alt="Roch GPU" width="560">

# Roch GPU 1.1.8

A native Rust tuning and monitoring tool for NVIDIA, AMD and Intel Arc GPUs on Windows, and AMD GPUs on Linux.

**[Download for Windows](https://github.com/1xroch/Roch-GPU/releases/latest)** · **[Install on Linux](docs/linux.md#install)**

On Windows, run `RochGPU.exe` and allow administrator access when prompted. On Linux, use the Arch package or the download in the [Linux guide](docs/linux.md#install): neither needs Rust.

- GPU tuning, fan controls, live telemetry (including a toggleable temp/power/voltage header strip in the main window) and saved profiles.
- Hot spot and per-chip memory temperatures on RTX 50 cards, which NVIDIA's driver no longer reports.
- Several GPUs in one PC, including two of the same model, each named by its maker.
- Custom themes, colours, fonts and layouts through the Settings gear.
- One executable. No .NET or HWiNFO required.
- The same window and command line on Linux, on Wayland or X11.

## What's new in 1.1.8

- **Lighter Telemetry on Radeon cards:** video memory comes from a faster driver call. On an RX 7900 XT with AMD's launch driver live readings went from about 3.3 % of one core to 0.3 %.
- **RX 7900 fixes:** opening Telemetry no longer crashes with AMD's December 2022 driver, a cool card no longer reports thermal throttling, and GPU Info names the RX 7900 XT's unit counts and bus width.
- **Telemetry opens clean:** sensors the card lacks no longer appear, and minimums no longer start at 0.
- **Tray fix:** the window keeps updating if something other than the tray brings it back.


## What's new in 1.1.7

- **Main window live telemetry:** live GPU temperature, power draw, and core voltage shown above the V/F Curve, XOC, and Fan buttons, with a toggle in Settings to hide or show the strip.
- **Telemetry and GPU Info audit:** audited NVIDIA, AMD, and Intel Arc telemetry sensors and GPU Info fields for parity with Roch Monitor and Roch Viewer.
- **Lower gaming overhead and faster launch:** faster click-to-visible startup (background driver probe and font loading, immediate first telemetry repaint, no redundant tuning reads), reduced idle CPU and memory footprint, and a smaller release executable.

## Supported GPUs

| GPU | Windows | Linux | Tested on |
|---|---|---|---|
| NVIDIA RTX 50 series | Yes | No | RTX 5070 Ti, RTX 5060 Ti (two in one PC) |
| NVIDIA RTX 40 series | Yes | No | RTX 4070 Ti, RTX 4070 |
| AMD RDNA 4 (RX 9000 series) | Yes | Yes, not yet run on a real card | RX 9070 XT, on Windows |
| AMD RDNA 3 (RX 7000 series) | Yes | Yes | RX 7900 XT, on Windows and Linux |
| Intel Arc | Yes | No | Arc Pro B60 |

Support varies by GPU and driver, and other cards may work. See the [technical guide](docs/development.md#verification-status) for hardware validation and tuning limitations.

## Build from source

With Rust stable:

```console
cargo xtask build
```

On Linux, `cargo xtask install` puts `rochgpu` and a launcher entry in `~/.local`. See the [Linux guide](docs/linux.md) for the one step that needs root.

---

Created by **Roch** ([@1xroch](https://github.com/1xroch)). GPL-3.0-or-later · [Technical guide](docs/development.md) · [Third-party notices](THIRD-PARTY-NOTICES.md)

[YouTube](https://www.youtube.com/@MateoPcTech) | [X](https://x.com/1xroch) | [Discord](https://discord.gg/KfzExpKQHB)
