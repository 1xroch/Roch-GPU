//! One window at a time.
//!
//! A resident startup run sits in the tray when you double-click the desktop icon; without a guard
//! you get two elevated processes writing clocks and voltages to the same card, each unaware of the
//! other's applies. The check runs before the elevation prompt, so a redundant launch costs no UAC
//! dialog.
//!
//! Two integrity levels are in play: the logon instance is elevated (the task asks for the highest
//! privileges), while a launch from the shell starts medium and only elevates afterwards. A medium
//! process cannot open a high-integrity object for modify, so "access denied" here means the mutex
//! exists and belongs to a more privileged copy of us — which is a yes, not an error.

/// `Global\` so the logon copy and a shell launch see the same objects.
#[cfg(windows)]
pub const MUTEX_NAME: &str = "Global\\RochGPU.SingleInstance";
#[cfg(windows)]
pub const SHOW_EVENT_NAME: &str = "Global\\RochGPU.Show";

#[cfg(windows)]
mod imp {
    use std::sync::atomic::{AtomicIsize, Ordering};

    use windows_sys::Win32::Foundation::{
        CloseHandle, ERROR_ACCESS_DENIED, ERROR_ALREADY_EXISTS, GetLastError, HANDLE, LocalFree, WAIT_OBJECT_0,
    };
    use windows_sys::Win32::Security::Authorization::{
        ConvertStringSecurityDescriptorToSecurityDescriptorW, SDDL_REVISION_1,
    };
    use windows_sys::Win32::Security::{PSECURITY_DESCRIPTOR, SECURITY_ATTRIBUTES};
    use windows_sys::Win32::System::Threading::{
        CreateEventW, CreateMutexW, EVENT_MODIFY_STATE, INFINITE, MUTEX_MODIFY_STATE, OpenEventW, OpenMutexW,
        SYNCHRONIZATION_SYNCHRONIZE, SetEvent, WaitForSingleObject,
    };

    /// The claimed mutex, held (never closed) for the life of the process.
    static HELD: AtomicIsize = AtomicIsize::new(0);

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    pub fn claim() -> bool {
        let name = wide(super::MUTEX_NAME);
        // SAFETY: `name` is NUL-terminated; the handle is either kept or closed.
        unsafe {
            let h = CreateMutexW(std::ptr::null(), 1, name.as_ptr());
            if h.is_null() {
                return false; // access denied: an elevated copy holds it
            }
            if GetLastError() == ERROR_ALREADY_EXISTS {
                CloseHandle(h);
                return false;
            }
            HELD.store(h as isize, Ordering::SeqCst);
            true
        }
    }

    pub fn already_running() -> bool {
        let name = wide(super::MUTEX_NAME);
        // SAFETY: `name` is NUL-terminated; an opened handle is closed at once.
        unsafe {
            let h = OpenMutexW(MUTEX_MODIFY_STATE | SYNCHRONIZATION_SYNCHRONIZE, 0, name.as_ptr());
            if !h.is_null() {
                CloseHandle(h);
                return true;
            }
            GetLastError() == ERROR_ACCESS_DENIED
        }
    }

    pub fn ask_existing_to_show() {
        let name = wide(super::SHOW_EVENT_NAME);
        // SAFETY: as above. Best effort: an event made without the descriptor below (an older
        // build) cannot be opened from a lower integrity, and then this copy simply steps aside.
        unsafe {
            let h = OpenEventW(EVENT_MODIFY_STATE, 0, name.as_ptr());
            if !h.is_null() {
                SetEvent(h);
                CloseHandle(h);
            }
        }
    }

    /// Who may signal the show event: any signed-in user's process up to medium integrity, as well
    /// as SYSTEM and administrators. The running copy is usually the elevated logon one, and an
    /// elevated process's objects get its default DACL (administrators and SYSTEM) and a high
    /// integrity label, so the double-click launch, which asks before it elevates and runs at
    /// medium, could not open the event to signal it: the window stayed in the tray, in exactly the
    /// case this event exists for. Signalling is all it allows (EVENT_MODIFY_STATE | SYNCHRONIZE),
    /// and all a signal does is show the window.
    const SHOW_EVENT_SDDL: &str = "D:(A;;0x100002;;;AU)(A;;GA;;;SY)(A;;GA;;;BA)S:(ML;;NW;;;ME)";

    /// The descriptor from [`SHOW_EVENT_SDDL`], to free with `LocalFree`; null if it would not parse.
    pub(super) fn show_event_descriptor() -> PSECURITY_DESCRIPTOR {
        let sddl = wide(SHOW_EVENT_SDDL);
        let mut descriptor: PSECURITY_DESCRIPTOR = std::ptr::null_mut();
        // SAFETY: `sddl` is NUL-terminated; on success the descriptor is a LocalAlloc block we own.
        let ok = unsafe {
            ConvertStringSecurityDescriptorToSecurityDescriptorW(
                sddl.as_ptr(),
                SDDL_REVISION_1,
                &mut descriptor,
                std::ptr::null_mut(),
            )
        };
        if ok == 0 { std::ptr::null_mut() } else { descriptor }
    }

    pub fn listen_for_show_requests(show: Box<dyn Fn() + Send>) {
        let name = wide(super::SHOW_EVENT_NAME);
        let descriptor = show_event_descriptor();
        let attributes = SECURITY_ATTRIBUTES {
            nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: descriptor,
            bInheritHandle: 0,
        };
        // Without a descriptor (it would not parse), the default one: the event still works within
        // one integrity level.
        let security = if descriptor.is_null() { std::ptr::null() } else { &attributes as *const _ };
        // SAFETY: auto-reset event, never closed while the listener thread can wait on it. The
        // descriptor is copied into the object, so it is freed once the call returns.
        let h = unsafe { CreateEventW(security, 0, 0, name.as_ptr()) };
        if !descriptor.is_null() {
            // SAFETY: allocated by ConvertStringSecurityDescriptorToSecurityDescriptorW above.
            unsafe { LocalFree(descriptor as _) };
        }
        if h.is_null() {
            return;
        }
        let raw = h as isize;
        let _ =
            std::thread::Builder::new().name("RochGPU show listener".into()).stack_size(64 * 1024).spawn(move || {
                let h = raw as HANDLE;
                // SAFETY: the handle stays open for the process's life.
                while unsafe { WaitForSingleObject(h, INFINITE) } == WAIT_OBJECT_0 {
                    show();
                }
            });
    }
}

/// A Unix socket stands in for both the mutex and the event: something listening on it means a copy
/// is running, and writing to it asks that copy to come forward. Unlike a lock file, a socket left
/// behind by a crash answers nobody, so it cannot keep the next launch out.
#[cfg(not(windows))]
mod imp {
    use std::fs::OpenOptions;
    use std::io::{Read as _, Write as _};
    use std::os::unix::fs::{DirBuilderExt as _, MetadataExt as _, OpenOptionsExt as _, PermissionsExt as _};
    use std::os::unix::io::AsRawFd as _;
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;
    use std::time::Duration;

    /// Bound by `claim`, handed to the listener thread later.
    static LISTENER: Mutex<Option<UnixListener>> = Mutex::new(None);

    const SHOW: &[u8; 4] = b"show";

    fn socket_path() -> PathBuf {
        match std::env::var_os("XDG_RUNTIME_DIR") {
            Some(dir) => PathBuf::from(dir).join("roch-gpu.sock"),
            // No per-user directory (a service, or sudo), so create a private 0700 subdir per UID.
            None => {
                let uid = std::fs::metadata("/proc/self").map(|m| m.uid()).unwrap_or(0);
                let dir = std::env::temp_dir().join(format!("roch-gpu-{uid}"));
                let _ = std::fs::DirBuilder::new().mode(0o700).create(&dir);
                if std::fs::symlink_metadata(&dir).is_ok_and(|m| m.is_dir() && m.uid() == uid) {
                    let _ = std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700));
                    dir.join("roch-gpu.sock")
                } else {
                    std::env::temp_dir().join(format!("roch-gpu-{uid}.sock"))
                }
            }
        }
    }

    fn lock_path(socket: &Path) -> PathBuf {
        socket.with_extension("lock")
    }

    pub(super) fn bind(path: &Path) -> Option<UnixListener> {
        // A stale socket from a crashed run refuses the connection and is safe to replace.
        let _ = std::fs::remove_file(path);
        let listener = UnixListener::bind(path).ok()?;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
        Some(listener)
    }

    pub fn claim() -> bool {
        let path = socket_path();
        let lock = OpenOptions::new().create(true).write(true).truncate(false).mode(0o600).open(lock_path(&path)).ok();
        if let Some(ref f) = lock {
            // SAFETY: `f` is an open descriptor owned by this call; LOCK_EX serializes stale-socket
            // replacement across concurrent launches, and releases when `lock` drops.
            unsafe {
                libc::flock(f.as_raw_fd(), libc::LOCK_EX);
            }
        }
        // Binding comes first because only one of two launches at the same moment can win it. Removing
        // the file is for when that fails and nothing answers: what a crashed run left behind.
        let listener = match UnixListener::bind(&path) {
            Ok(listener) => {
                let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
                Some(listener)
            }
            Err(_) if UnixStream::connect(&path).is_ok() => return false,
            Err(_) => bind(&path),
        };
        // Failing to make the socket is no reason to refuse to run: it only loses the second-launch
        // handshake, the same as on a machine without one.
        if let (Some(listener), Ok(mut held)) = (listener, LISTENER.lock()) {
            *held = Some(listener);
        }
        true
    }

    /// The socket file stays, answering nobody, as after a crash; the next `claim` replaces it.
    pub fn release() {
        if let Ok(mut held) = LISTENER.lock() {
            *held = None;
        }
    }

    pub fn already_running() -> bool {
        UnixStream::connect(socket_path()).is_ok()
    }

    pub fn ask_existing_to_show() {
        if let Ok(mut stream) = UnixStream::connect(socket_path()) {
            let _ = stream.write_all(SHOW);
        }
    }

    /// Serve the socket until the process ends. `already_running` connects too, and says nothing, so
    /// only the word itself brings the window forward.
    pub(super) fn serve(listener: UnixListener, show: Box<dyn Fn() + Send>) {
        for stream in listener.incoming().flatten() {
            let mut stream = stream;
            let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
            let mut word = [0u8; 4];
            if stream.read_exact(&mut word).is_ok() && &word == SHOW {
                show();
            }
        }
    }

    pub fn listen_for_show_requests(show: Box<dyn Fn() + Send>) {
        let Some(listener) = LISTENER.lock().ok().and_then(|mut held| held.take()) else { return };
        let _ = std::thread::Builder::new().name("RochGPU show listener".into()).spawn(move || serve(listener, show));
    }
}

/// True when this process is the first one. Keeps the mutex for the process's life.
pub fn claim() -> bool {
    imp::claim()
}

/// Stop being the running copy, for one that is done with the card but not quite finished: a launch in
/// the meantime opens its own window instead of asking this one, which has none.
#[cfg(not(windows))]
pub fn release() {
    imp::release()
}

/// Is one already running? Asked before elevating, so it must survive being refused.
pub fn already_running() -> bool {
    imp::already_running()
}

/// Ask the running copy to show itself (best effort).
pub fn ask_existing_to_show() {
    imp::ask_existing_to_show()
}

/// Listen for a later launch asking us to come back from the tray. `show` runs on a background
/// thread; marshal to the UI thread from it.
pub fn listen_for_show_requests(show: impl Fn() + Send + 'static) {
    imp::listen_for_show_requests(Box::new(show))
}

#[cfg(all(test, not(windows)))]
mod tests {
    use std::io::Write as _;
    use std::os::unix::net::UnixStream;
    use std::sync::mpsc::channel;
    use std::time::Duration;

    use super::imp;

    #[test]
    fn only_the_word_brings_a_running_copy_forward_and_a_stale_socket_is_replaced() {
        let path = std::env::temp_dir().join(format!("roch-gpu-test-{}.sock", std::process::id()));
        // What a crashed run leaves behind: a socket file nothing is listening on.
        drop(std::os::unix::net::UnixListener::bind(&path).unwrap());
        // Another test starting a program holds a copy of every open socket until that program is
        // running, so this one can go on answering for a moment after it is dropped.
        let refused = (0..200).any(|_| {
            let refused = UnixStream::connect(&path).is_err();
            if !refused {
                std::thread::sleep(Duration::from_millis(10));
            }
            refused
        });
        assert!(path.exists() && refused);

        let listener = imp::bind(&path).unwrap();
        let (tx, rx) = channel();
        std::thread::spawn(move || imp::serve(listener, Box::new(move || tx.send(()).unwrap())));

        // Asking whether a copy is running does not count as asking it to show itself.
        drop(UnixStream::connect(&path).unwrap());
        UnixStream::connect(&path).unwrap().write_all(b"nope").unwrap();
        assert!(rx.recv_timeout(Duration::from_millis(400)).is_err());

        UnixStream::connect(&path).unwrap().write_all(b"show").unwrap();
        assert!(rx.recv_timeout(Duration::from_secs(5)).is_ok());
        let _ = std::fs::remove_file(&path);
    }
}

#[cfg(all(test, windows))]
mod windows_tests {
    /// The show event's descriptor parses, so a medium-integrity launch can signal an elevated copy.
    #[test]
    fn the_show_event_descriptor_parses() {
        let descriptor = super::imp::show_event_descriptor();
        assert!(!descriptor.is_null());
        // SAFETY: allocated by ConvertStringSecurityDescriptorToSecurityDescriptorW.
        unsafe { windows_sys::Win32::Foundation::LocalFree(descriptor as _) };
    }
}
