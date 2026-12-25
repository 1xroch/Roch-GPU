//! What the window and the helper say to each other: one JSON value to a line, one answer to each
//! question, in order. Both ends are the same build of the same program, and the helper's first line
//! ([`Hello`]) says which, so a mismatch is never guessed at.

use std::io::{self, BufRead, Read, Write};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use roch_core::{GpuTuningState, VfCurveSample};

/// The most one line may carry. The longest is an edited V/F curve, some 10 KB.
pub const MAX_LINE: u64 = 1 << 18;

/// The helper's first line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Hello {
    pub version: String,
    /// Why it cannot change the card, when it cannot.
    pub error: Option<String>,
}

impl Hello {
    pub fn new(error: Option<String>) -> Self {
        Hello { version: env!("CARGO_PKG_VERSION").into(), error }
    }
}

/// Every change the helper makes. Nothing else in the driver can be reached through it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Change {
    CoreOffset(i32),
    MemoryOffset(i32),
    PowerLimit(i32),
    TempLimit(i32),
    VoltageBoost(i32),
    VoltageCurveOffset { offset_mv: i32, extra_clock_mhz: i32 },
    VoltageLock(i32),
    NvvddMax(i32),
    MsvddMax(i32),
    NvvddFloor(i32),
    MsvddFloor(i32),
    XbarOffset(i32),
    SysOffset(i32),
    VideoOffset(i32),
    ClockRange { min_mhz: i32, max_mhz: i32 },
    MemoryLock { min_mhz: i32, max_mhz: i32 },
    NvvddOcp(i32),
    MsvddOcp(i32),
    FanSpeed { fan: i32, percent: i32 },
    FanAuto,
    VfTargets(Vec<VfCurveSample>),
    Reset,
}

/// `bus` is the card's PCI bus number.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Request {
    Change {
        bus: u32,
        change: Change,
    },
    DomainOffset {
        bus: u32,
        slot: i32,
        mhz: i32,
    },
    TuningState {
        bus: u32,
    },
    VoltageLock {
        bus: u32,
    },
    Registers {
        bus: u32,
        offsets: Vec<u32>,
    },
    /// The window is closing in good order, and fans it left on a fixed speed are meant to stay there.
    /// No answer. Without this the end of the stream means it died.
    Leave,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Reply {
    Done,
    Status(i32),
    TuningState(Box<GpuTuningState>),
    VoltageLock {
        millivolts: i32,
        mechanism: String,
    },
    Registers(Vec<Option<u32>>),
    /// The change was not made, and why.
    Refused(String),
}

pub fn write_line(to: &mut impl Write, value: &impl Serialize) -> io::Result<()> {
    let mut line = serde_json::to_vec(value)?;
    line.push(b'\n');
    to.write_all(&line)?;
    to.flush()
}

/// The next line's value. An error for the end of the stream, a line past [`MAX_LINE`], or one that is
/// not the value expected.
pub fn read_line<T: DeserializeOwned>(from: &mut impl BufRead) -> io::Result<T> {
    let mut line = Vec::new();
    from.take(MAX_LINE).read_until(b'\n', &mut line)?;
    if line.last() != Some(&b'\n') {
        return Err(if line.is_empty() {
            io::ErrorKind::UnexpectedEof.into()
        } else {
            io::Error::new(io::ErrorKind::InvalidData, "a line was cut short")
        });
    }
    Ok(serde_json::from_slice(&line)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round_trip<T: Serialize + DeserializeOwned + PartialEq + std::fmt::Debug>(value: T) {
        let mut line = Vec::new();
        write_line(&mut line, &value).unwrap();
        assert_eq!(line.iter().filter(|&&b| b == b'\n').count(), 1);
        assert_eq!(read_line::<T>(&mut line.as_slice()).unwrap(), value);
    }

    #[test]
    fn what_is_said_arrives_as_it_was() {
        round_trip(Hello::new(Some("no\ndriver".into())));
        round_trip(Request::Change { bus: 1, change: Change::ClockRange { min_mhz: 180, max_mhz: 2800 } });
        round_trip(Request::Change {
            bus: 1,
            change: Change::VfTargets(vec![VfCurveSample::new(80, 950, 2557, 2600); 255]),
        });
        round_trip(Request::Registers { bus: 1, offsets: vec![0x00AD_0AA0] });
        round_trip(Request::Leave);
        round_trip(Reply::Registers(vec![Some(7), None]));
        round_trip(Reply::TuningState(Box::new(GpuTuningState { core_offset_mhz: -30, ..Default::default() })));
        round_trip(Reply::Refused("no".into()));
    }

    #[test]
    fn a_line_that_is_cut_short_too_long_or_not_ours_is_an_error() {
        let read = |mut text: &[u8]| read_line::<Request>(&mut text);
        assert_eq!(read(b"").unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
        assert!(read(b"{\"TuningState\":{\"bus\":1}}").is_err(), "no newline");
        assert!(read(b"{\"TuningState\":{\"bus\":1}}\n").is_ok());
        assert!(read(b"{\"Shell\":\"rm\"}\n").is_err());
        let mut long = vec![b' '; MAX_LINE as usize + 10];
        long.push(b'\n');
        assert!(read(&long).is_err());
    }
}
