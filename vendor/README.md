# Patched libraries

Copies of two published crates, each with one small fix, used through `[patch.crates-io]` in
`Cargo.toml`.

| Folder | Crate | Changed file |
|---|---|---|
| `winit` | winit 0.30.13 (Apache-2.0) | `src/platform_impl/linux/wayland/seat/pointer/mod.rs` |
| `smithay-clipboard` | smithay-clipboard 0.7.3 (MIT) | `src/state.rs` |

**Why.** On Wayland, when the last mouse goes away (a KVM switch, an unplugged receiver) while one of
its events is still queued, both crates look up data on a pointer object that no longer exists and
panic. In winit that closes the program; in smithay-clipboard it ends the thread behind copy and
paste. The fix is the same in both: `pointer_frame` ignores an event whose pointer has no data.

**What was left out.** winit's `docs` folder (images for its web documentation), and the files cargo
adds to a published crate (`Cargo.lock`, `Cargo.toml.orig`, `.cargo_vcs_info.json`).

**To remove them.** Once a release of a crate has the fix, delete its folder and its line under
`[patch.crates-io]`, then run `cargo update -p <crate>`.
