//! The window's end of the helper: starting it, asking it, and what to do when it says no.

use std::io::{self, BufReader};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::{Duration, Instant};

use roch_core::{GpuError, Result};

use super::protocol::{self, Hello, Reply, Request};
use super::{HELPER_ARG, install};

/// After a declined prompt, how long before a change asks again. One Apply is a dozen changes, and each
/// would put its own prompt up.
const ASK_AGAIN: Duration = Duration::from_secs(20);

/// A running helper.
struct Link {
    child: Child,
    /// `None` only while dropping.
    input: Option<ChildStdin>,
    output: BufReader<ChildStdout>,
}

impl Drop for Link {
    fn drop(&mut self) {
        // Told it is over, and that this was no crash, the helper leaves; then it is reaped.
        if let Some(mut input) = self.input.take() {
            let _ = protocol::write_line(&mut input, &Request::Leave);
        }
        let _ = self.child.wait();
    }
}

impl Link {
    fn start(mut command: Command) -> std::result::Result<Link, String> {
        command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
        let mut child = match command.spawn() {
            Ok(child) => child,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                return Err("Changing this card needs root, and pkexec (polkit) is not installed to ask for it.".into());
            }
            Err(e) => return Err(format!("Could not start the NVIDIA helper: {e}.")),
        };
        let (Some(input), Some(output)) = (child.stdin.take(), child.stdout.take()) else {
            let _ = child.kill();
            let _ = child.wait();
            return Err("Could not talk to the NVIDIA helper.".into());
        };
        let mut link = Link { child, input: Some(input), output: BufReader::new(output) };
        match protocol::read_line::<Hello>(&mut link.output) {
            Ok(Hello { error: Some(reason), .. }) => Err(reason),
            Ok(hello) if hello != Hello::new(None) => Err(format!(
                "The NVIDIA helper is version {}, and this is {}.",
                hello.version,
                Hello::new(None).version
            )),
            Ok(_) => Ok(link),
            // Not a word: pkexec left without running anything, which is what declining looks like.
            Err(_) => {
                drop(link.input.take());
                Err(no_hello_message(link.child.wait().ok().and_then(|s| s.code())))
            }
        }
    }

    fn ask(&mut self, request: &Request) -> io::Result<Reply> {
        let input = self.input.as_mut().ok_or(io::ErrorKind::BrokenPipe)?;
        protocol::write_line(input, request)?;
        protocol::read_line(&mut self.output)
    }
}

/// What pkexec's exit code says. 126 is a dismissed or refused prompt, 127 no way to ask at all.
fn no_hello_message(status: Option<i32>) -> String {
    match status {
        Some(126) => "Changing this card needs root, and the prompt was declined.".into(),
        Some(127) => "Changing this card needs root, and there is no polkit agent running to ask for it.".into(),
        other => format!("Changing this card needs root, and pkexec could not provide it ({other:?})."),
    }
}

/// `pkexec <this program> --nvidia-helper`: with `rochgpu setup` run, no prompt. `quiet` is for a start
/// nobody asked for: over SSH, where the rule does not hold, pkexec would ask in the terminal.
fn helper_command(quiet: bool) -> io::Result<Command> {
    let program = install::helper_program()?;
    let mut command = Command::new("pkexec");
    if quiet {
        command.arg("--disable-internal-agent");
    }
    // pkexec refuses to run at all when SHELL is not listed in /etc/shells, as one installed by a
    // version manager often is, and it has no use for the value.
    command.env_remove("SHELL").arg(program).arg(HELPER_ARG);
    Ok(command)
}

/// The helper, when there is one, and why not, when there is not.
#[derive(Default)]
pub struct Access {
    link: Option<Link>,
    refused: Option<(Instant, String)>,
}

impl Access {
    pub fn is_running(&self) -> bool {
        self.link.is_some()
    }

    /// Why the last attempt to start it failed.
    pub fn refusal(&self) -> Option<&str> {
        self.refused.as_ref().map(|(_, reason)| reason.as_str())
    }

    /// Start the helper if it is not running.
    pub fn start(&mut self) -> std::result::Result<(), String> {
        self.start_with(|| helper_command(false))
    }

    /// Start it where setup has made that a matter of course. When it does not work out, the first change
    /// asks as if this had not been tried.
    pub fn start_quietly(&mut self) {
        let _ = self.start_with(|| helper_command(true));
        self.refused = None;
    }

    /// [`Self::start`] for a change, whose error says what to do about it.
    pub fn allow(&mut self) -> Result<()> {
        self.start().map_err(|reason| {
            GpuError::new(format!(
                "{reason} Run `{}` once to allow this user, or run this command with sudo.",
                roch_amdgpu::sysfs::setup_command("")
            ))
        })
    }

    fn start_with(&mut self, command: impl FnOnce() -> io::Result<Command>) -> std::result::Result<(), String> {
        if self.link.is_some() {
            return Ok(());
        }
        if let Some((when, reason)) = &self.refused
            && when.elapsed() < ASK_AGAIN
        {
            return Err(reason.clone());
        }
        let started = command().map_err(|e| format!("Could not find this program: {e}.")).and_then(Link::start);
        match started {
            Ok(link) => {
                self.link = Some(link);
                self.refused = None;
                Ok(())
            }
            Err(reason) => {
                self.refused = Some((Instant::now(), reason.clone()));
                Err(reason)
            }
        }
    }

    /// Ask the helper. With `may_start`, one that is not running is started, which can put a password
    /// prompt up. A refusal is an error; the helper stays up after one.
    pub fn ask(&mut self, request: &Request, may_start: bool) -> Result<Reply> {
        if may_start {
            self.allow()?;
        }
        let Some(link) = &mut self.link else { return Err(GpuError::new("The NVIDIA helper is not running.")) };
        match link.ask(request) {
            Ok(Reply::Refused(reason)) => Err(GpuError::new(reason)),
            Ok(reply) => Ok(reply),
            Err(e) => {
                // Nothing after this can be trusted to be in step.
                self.link = None;
                Err(GpuError::new(format!("The NVIDIA helper stopped: {e}.")))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stand-in helper: a shell script on the other end of the pipes.
    fn access(script: &str) -> (Access, std::result::Result<(), String>) {
        let mut access = Access::default();
        let result = access.start_with(|| {
            let mut command = Command::new("sh");
            command.args(["-c", script]);
            Ok(command)
        });
        (access, result)
    }

    fn hello(error: Option<&str>) -> String {
        format!("printf '%s\\n' '{}'", serde_json::to_string(&Hello::new(error.map(String::from))).unwrap())
    }

    const STATE: Request = Request::TuningState { bus: 1 };

    #[test]
    fn a_question_is_answered_and_a_refusal_leaves_the_helper_up() {
        let script = format!(
            "{}; read a; echo '{{\"Status\":0}}'; read b; echo '{{\"Refused\":\"too much\"}}'; read c; echo '\"Done\"'; cat >/dev/null",
            hello(None)
        );
        let (mut a, started) = access(&script);
        started.unwrap();
        assert_eq!(a.ask(&STATE, false).unwrap(), Reply::Status(0));
        assert_eq!(a.ask(&STATE, false).unwrap_err().message, "too much");
        assert!(a.is_running());
        assert_eq!(a.ask(&STATE, false).unwrap(), Reply::Done);
    }

    #[test]
    fn a_helper_that_stops_is_not_asked_again() {
        let (mut a, started) = access(&format!("{}; exit 0", hello(None)));
        started.unwrap();
        assert!(a.ask(&STATE, false).unwrap_err().message.contains("stopped"));
        assert!(!a.is_running());
        assert!(a.ask(&STATE, false).unwrap_err().message.contains("not running"));
    }

    #[test]
    fn why_there_is_no_helper_is_kept_and_not_asked_twice_in_a_row() {
        let (mut a, started) = access(&hello(Some("no driver")));
        assert_eq!(started.unwrap_err(), "no driver");
        assert_eq!(a.refusal(), Some("no driver"));
        let again = a.start_with(|| panic!("it would put a second prompt up"));
        assert_eq!(again.unwrap_err(), "no driver");

        let (_, declined) = access("exit 126");
        assert!(declined.unwrap_err().contains("declined"));
        let (_, no_agent) = access("exit 127");
        assert!(no_agent.unwrap_err().contains("polkit agent"));
    }

    #[test]
    fn another_build_of_the_helper_is_not_taken_up() {
        let (_, started) = access(r#"echo '{"version":"0.0.1","error":null}'"#);
        assert!(started.unwrap_err().contains("0.0.1"));
    }
}
