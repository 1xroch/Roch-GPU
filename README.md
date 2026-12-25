<img src="assets/logo.svg" alt="Roch GPU" width="560">

# Roch GPU 1.2.0

A native Rust tuning and monitoring tool for NVIDIA, AMD and Intel Arc GPUs on Windows, and NVIDIA and AMD GPUs on Linux.

**[Download for Windows](https://github.com/1xroch/Roch-GPU/releases/latest)** · **[Install on Linux](docs/linux.md#install)**

On Windows, run `RochGPU.exe` and allow administrator access when prompted. On Linux, use the Arch package or the download in the [Linux guide](docs/linux.md#install): neither needs Rust.

- GPU tuning, fan controls, live telemetry (including a toggleable temp/power/voltage header strip in the main window) and saved profiles.
- Hot spot and per-chip memory temperatures on RTX 50 cards, which NVIDIA's driver no longer reports.
- Several GPUs in one PC, including two of the same model, each named by its maker.
- Custom themes, colours, fonts and layouts through the Settings gear.
- One executable. No .NET or HWiNFO required.
- The same window and command line on Linux, on Wayland or X11.

## What's new in 1.2.0

- **NVIDIA cards on Linux:** the same window, command line and tuning as on Windows, through NVIDIA's own driver: clocks, voltage, V/F curve, power limit, fans, telemetry and profiles. Run on an RTX 5070 Ti.
- **One setup step on Linux:** `sudo ~/.local/bin/rochgpu setup` lets you tune without a password each time, and shows an RTX 50 card's hot spot and memory chip temperatures.
- **Radeon RX 7000 on Linux:** changing one setting no longer lets the firmware drop the others, and a fan curve keeps the shape you drew.
- **Stricter command line:** an unknown option is refused before anything is written, and a figure on the wrong scale is left out with a note.
- **Fixes:** `--uv 0` takes an undervolt off again, a clock range is kept, "Reset to stock" shows the right curve, and on Wayland the window no longer closes when the mouse is unplugged or switched away by a KVM.

## What's new in 1.1.8

- **Lighter Telemetry on Radeon cards:** video memory comes from a faster driver call. On an RX 7900 XT with AMD's launch driver live readings went from about 3.3 % of one core to 0.3 %.
- **RX 7900 fixes:** opening Telemetry no longer crashes with AMD's December 2022 driver, a cool card no longer reports thermal throttling, and GPU Info names the RX 7900 XT's unit counts and bus width.
- **Telemetry opens clean:** sensors the card lacks no longer appear, and minimums no longer start at 0.
- **Tray fix:** the window keeps updating if something other than the tray brings it back.

## Supported GPUs

| GPU | Windows | Linux | Tested on |
|---|---|---|---|
| NVIDIA RTX 50 series | Yes | Yes | RTX 5070 Ti, on Windows and Linux; RTX 5060 Ti (two in one PC), on Windows |
| NVIDIA RTX 40 series | Yes | Yes, not yet run on a real card | RTX 4070 Ti, RTX 4070, on Windows |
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
