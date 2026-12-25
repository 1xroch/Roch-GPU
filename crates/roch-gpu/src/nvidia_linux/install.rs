//! The NVIDIA half of `rochgpu setup`: a polkit rule that lets one person start one program, with
//! exactly the helper argument, from their own active session, without a password.
//!
//! The program has to be one nobody but root can change, or the rule would hand out root:
//!
//! * installed by a package (`/usr/bin/rochgpu`), it already is, so the rule names it, and an update that
//!   replaces it in place keeps working;
//! * anywhere else (`~/.local/bin`, where anything running as you could replace it), setup copies it to
//!   [`INSTALLED`], root-owned, and the rule names the copy. The window uses the copy only while it is
//!   this same build, so after an update it asks again until setup is run again.

use std::io::Write;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use roch_core::services::profile_store::storage_root;

use super::HELPER_ARG;
use crate::linux_setup::RULES_PATH;

/// The root-owned copy setup installs for a program that is not already root's.
pub const INSTALLED: &str = "/usr/local/libexec/rochgpu-helper";
/// The polkit rule.
pub const RULE_FILE: &str = "/etc/polkit-1/rules.d/49-rochgpu.rules";
/// How setup's udev file, which anyone can read, records what the rule, which nobody can, names.
const RECORD: &str = "# NVIDIA helper: ";

/// Whether this machine has an NVIDIA card on NVIDIA's own driver.
pub fn has_card() -> bool {
    std::fs::read_dir("/proc/driver/nvidia/gpus").is_ok_and(|mut gpus| gpus.next().is_some())
}

fn owned_by_root_alone(meta: &std::fs::Metadata) -> bool {
    meta.uid() == 0 && meta.mode() & 0o022 == 0
}

/// Every folder above `path` is root's and writable by nobody else, since whoever can write a folder can
/// swap the file inside it.
fn folders_protected(path: &Path) -> bool {
    path.ancestors()
        .skip(1)
        .all(|dir| dir.as_os_str().is_empty() || std::fs::metadata(dir).is_ok_and(|m| owned_by_root_alone(&m)))
}

/// Root-owned and writable by nobody else: the file, and every folder above it.
fn root_protected(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|m| m.is_file() && owned_by_root_alone(&m)) && folders_protected(path)
}

/// The copy is root's alone and byte for byte this program.
fn copy_matches(exe: &Path) -> bool {
    let copy = Path::new(INSTALLED);
    if !root_protected(copy) {
        return false;
    }
    match (std::fs::metadata(exe), std::fs::metadata(copy)) {
        (Ok(own), Ok(other)) if own.len() == other.len() => {
            matches!((std::fs::read(exe), std::fs::read(copy)), (Ok(a), Ok(b)) if a == b)
        }
        _ => false,
    }
}

/// This program's path. After an update with the window open the kernel adds " (deleted)" to it, which
/// names nothing; what is there now is the new version, and the helper's first line says so.
fn own_path() -> std::io::Result<PathBuf> {
    let exe = std::env::current_exe()?;
    Ok(match exe.to_str() {
        Some(path) if !exe.exists() => PathBuf::from(roch_amdgpu::sysfs::live_path(path)),
        _ => exe,
    })
}

/// The program to hand pkexec: this one when nobody but root can change it, else the copy while it is
/// this very build, else this one, which brings the prompt back rather than run an older helper.
pub fn helper_program() -> std::io::Result<PathBuf> {
    let exe = own_path()?;
    Ok(if root_protected(&exe) || !copy_matches(&exe) { exe } else { PathBuf::from(INSTALLED) })
}

/// The program the rule lets `user` start, from the record in the udev file's text.
fn recorded<'a>(rules: &'a str, user: &str) -> Option<&'a str> {
    let (program, who) = rules.lines().find_map(|l| l.strip_prefix(RECORD))?.rsplit_once(" for ")?;
    (who == user).then_some(program)
}

/// The record itself, for setup to put in the udev file.
pub fn record(program: &str, user: &str) -> String {
    format!("{RECORD}{program} for {user}\n")
}

/// Whether the helper starts without a prompt: setup was run for this user, and names the program that
/// would be started.
pub fn is_ready() -> bool {
    let Ok(rules) = std::fs::read_to_string(RULES_PATH) else { return false };
    let Some(user) = std::fs::metadata("/proc/self").ok().and_then(|m| storage_root::account_with_id(m.uid())) else {
        return false;
    };
    let Some(program) = recorded(&rules, &user.name) else { return false };
    helper_program().is_ok_and(|p| p == Path::new(program))
}

/// A path as it can go into the rule as a plain string.
fn plain_path(path: &str) -> bool {
    path.starts_with('/') && !path.bytes().any(|b| b == b'"' || b == b'\\' || b.is_ascii_control())
}

/// `user` has been through [`crate::linux_setup::is_safe_user_name`], `program` through [`plain_path`].
fn rule_text(user: &str, program: &str) -> String {
    format!(
        "// Written by `rochgpu setup` for {user}; `sudo rochgpu setup --undo` removes it.\n\
         // Lets {user} start Roch GPU's NVIDIA helper without a password: only {program}, which\n\
         // nobody but root can change, only with {HELPER_ARG}, and only from an active local session.\n\
         polkit.addRule(function (action, subject) {{\n\
         \x20   if (action.id == \"org.freedesktop.policykit.exec\" &&\n\
         \x20       action.lookup(\"program\") == \"{program}\" &&\n\
         \x20       action.lookup(\"command_line\") == \"{program} {HELPER_ARG}\" &&\n\
         \x20       subject.user == \"{user}\" && subject.local && subject.active) {{\n\
         \x20       return polkit.Result.YES;\n\
         \x20   }}\n\
         }});\n"
    )
}

/// Write `bytes` to `target` through a temporary name beside it, root's with `mode`, so what is there is
/// always whole. With `program`, refused in a folder anyone but root can write.
fn put(target: &Path, bytes: &[u8], mode: u32, program: bool) -> Result<(), String> {
    let folder = target.parent().ok_or("no folder")?;
    let at = |p: &Path, e: std::io::Error| format!("{}: {e}", p.display());
    std::fs::create_dir_all(folder).map_err(|e| at(folder, e))?;
    if program && !folders_protected(target) {
        return Err(format!(
            "{} or a folder above it can be written by someone other than root, so a program there could be replaced",
            folder.display()
        ));
    }
    let name = target.file_name().and_then(|n| n.to_str()).unwrap_or("file");
    let temporary = folder.join(format!(".{name}.new"));
    let _ = std::fs::remove_file(&temporary);
    let write = || -> Result<(), String> {
        // create_new: never through whatever is already at that name, a link included.
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&temporary)
            .map_err(|e| at(&temporary, e))?;
        file.write_all(bytes).and_then(|()| file.sync_all()).map_err(|e| at(&temporary, e))?;
        std::os::unix::fs::fchown(&file, Some(0), Some(0)).map_err(|e| at(&temporary, e))?;
        file.set_permissions(std::fs::Permissions::from_mode(mode)).map_err(|e| at(&temporary, e))?;
        std::fs::rename(&temporary, target).map_err(|e| at(target, e))
    };
    let result = write();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result
}

/// Install the copy, when one is needed, and the rule. Returns the program the rule names. Needs root.
pub fn install(user: &str) -> Result<String, String> {
    let exe = std::env::current_exe().map_err(|e| format!("could not find this program: {e}"))?;
    let copied = !root_protected(&exe);
    let program = if copied {
        let bytes = std::fs::read(&exe).map_err(|e| format!("{}: {e}", exe.display()))?;
        put(Path::new(INSTALLED), &bytes, 0o755, true)?;
        INSTALLED.to_string()
    } else {
        exe.display().to_string()
    };
    if !plain_path(&program) {
        return Err(format!("{program} cannot be named in a polkit rule"));
    }
    put(Path::new(RULE_FILE), rule_text(user, &program).as_bytes(), 0o644, false)?;
    if !copied && exe != Path::new(INSTALLED) {
        // An earlier home install's copy, which nothing names any more.
        let _ = std::fs::remove_file(INSTALLED);
    }
    Ok(program)
}

/// Take both away again, saying which files went.
pub fn uninstall() -> Vec<&'static str> {
    [RULE_FILE, INSTALLED].into_iter().filter(|f| std::fs::remove_file(f).is_ok()).collect()
}

/// What setup would write, for `--show`.
pub fn show(user: &str, out: &mut dyn Write) {
    let program = match std::env::current_exe() {
        Ok(exe) if root_protected(&exe) => exe.display().to_string(),
        _ => {
            let _ = writeln!(out, "\n# {INSTALLED}: a copy of this program that only root can change");
            INSTALLED.to_string()
        }
    };
    let _ = write!(out, "\n# {RULE_FILE}\n{}", rule_text(user, &program));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rule_names_one_program_one_argument_and_one_user() {
        let rule = rule_text("local", INSTALLED);
        assert!(rule.contains("action.lookup(\"program\") == \"/usr/local/libexec/rochgpu-helper\""));
        assert!(rule.contains("== \"/usr/local/libexec/rochgpu-helper --nvidia-helper\""));
        assert!(rule.contains("subject.user == \"local\" && subject.local && subject.active"));
        assert_eq!(rule.matches("Result.YES").count(), 1);
        assert_eq!(rule.matches('{').count(), rule.matches('}').count());
    }

    #[test]
    fn a_path_that_could_end_the_string_is_not_named() {
        assert!(plain_path("/usr/bin/rochgpu"));
        for bad in ["rochgpu", "/a\"b", "/a\\b", "/a\nb"] {
            assert!(!plain_path(bad), "{bad:?}");
        }
    }

    #[test]
    fn the_record_is_only_the_users_it_names() {
        let rules = format!("# Written\nACTION==\"add\"\n{}", record(INSTALLED, "local"));
        assert_eq!(recorded(&rules, "local"), Some(INSTALLED));
        assert_eq!(recorded(&rules, "other"), None);
        assert_eq!(recorded("ACTION==\"add\"\n", "local"), None);
    }

    #[test]
    fn a_program_anyone_can_replace_is_not_protected() {
        assert!(root_protected(Path::new("/usr/bin/env")));
        assert!(!root_protected(&std::env::current_exe().unwrap()));
        assert!(!root_protected(Path::new("/nowhere")));
    }
}
