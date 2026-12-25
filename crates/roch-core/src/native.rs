//! Loading vendor libraries from the installed driver.
//!
//! Every vendor library is resolved from System32 on Windows, and from the system's own library
//! folders on Linux — never beside the elevated executable or in its working folder, where a planted
//! one would run with administrator rights.

use crate::{GpuError, Result};

pub use libloading::Library;

/// Load `name` (e.g. "nvapi64.dll") from System32 only.
#[cfg(windows)]
pub fn load_system32(name: &str) -> Result<Library> {
    use libloading::os::windows::{LOAD_LIBRARY_SEARCH_SYSTEM32, Library as WinLibrary};
    // SAFETY: loading a driver-supplied library runs its DllMain; that is the point of the call,
    // and the search is restricted to System32.
    unsafe { WinLibrary::load_with_flags(name, LOAD_LIBRARY_SEARCH_SYSTEM32) }
        .map(Library::from)
        .map_err(|e| GpuError::new(format!("Could not load {name}: {e}")))
}

#[cfg(not(windows))]
pub fn load_system32(name: &str) -> Result<Library> {
    Err(GpuError::new(format!("{name} is only available on Windows")))
}

/// Where distributions put a driver's 64-bit libraries: Arch and most others, Fedora and openSUSE,
/// Debian and Ubuntu, and NixOS. All of them are root's to write.
#[cfg(target_os = "linux")]
const LIBRARY_FOLDERS: [&str; 4] = ["/usr/lib", "/usr/lib64", "/usr/lib/x86_64-linux-gnu", "/run/opengl-driver/lib"];

/// Load a driver library from the system's library folders, by full path: a bare name would let
/// `LD_LIBRARY_PATH` choose another, also for a program running as root.
#[cfg(target_os = "linux")]
pub fn load_driver_library(name: &str) -> Result<Library> {
    let mut why = None;
    for path in LIBRARY_FOLDERS.iter().map(|folder| std::path::Path::new(folder).join(name)) {
        if !path.exists() {
            continue;
        }
        // SAFETY: loading a driver-supplied library runs its initialisers; that is the point of the
        // call, and only the system's own folders are looked in.
        match unsafe { Library::new(&path) } {
            Ok(library) => return Ok(library),
            // A 32-bit copy in one folder does not rule out the right one in the next.
            Err(e) => why = Some(e.to_string()),
        }
    }
    Err(GpuError::new(match why {
        Some(why) => format!("Could not load {name}: {why}"),
        None => format!("{name} is not installed"),
    }))
}

/// Resolve an export as a copied function pointer. `F` must be an `extern "system"`/`"C"` fn
/// pointer type matching the export's real signature.
///
/// # Safety
/// The caller asserts the signature; a mismatch is undefined behaviour at call time. The pointer
/// is only valid while `lib` stays loaded.
pub unsafe fn symbol<F: Copy>(lib: &Library, name: &str) -> Result<F> {
    let mut cname = name.as_bytes().to_vec();
    cname.push(0);
    unsafe { lib.get::<F>(&cname) }.map(|s| *s).map_err(|e| GpuError::new(format!("Missing export {name}: {e}")))
}

/// Same as [`symbol`] but `None` when the export is absent (optional entry points).
///
/// # Safety
/// See [`symbol`].
pub unsafe fn optional_symbol<F: Copy>(lib: &Library, name: &str) -> Option<F> {
    unsafe { symbol::<F>(lib, name) }.ok()
}

/// Decode a NUL-terminated byte buffer (ANSI/UTF-8 from a vendor struct) into a String.
pub fn c_str(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).trim().to_string()
}

/// Decode a NUL-terminated i8 buffer (C `char[]`).
pub fn c_str_i8(chars: &[i8]) -> String {
    let bytes: Vec<u8> = chars.iter().map(|&c| c as u8).collect();
    c_str(&bytes)
}
