//! Numeric helpers that reproduce .NET semantics the original relied on.
//!
//! The C# code used `Math.Round(x)`, which rounds halves to even, and `Math.Clamp`, which throws
//! when the bounds are inverted. Rust's `f64::round` rounds halves away from zero and `clamp`
//! panics, so ports go through these instead.

/// `Math.Round(x)`: nearest integer, halves to even.
#[inline]
pub fn round_even(x: f64) -> f64 {
    x.round_ties_even()
}

/// `Math.Round(x, digits)`: halves to even at `digits` decimals.
#[inline]
pub fn round_even_to(x: f64, digits: i32) -> f64 {
    let scale = 10f64.powi(digits);
    (x * scale).round_ties_even() / scale
}

/// `(int)Math.Round(x)`.
#[inline]
pub fn round_even_i32(x: f64) -> i32 {
    x.round_ties_even() as i32
}

/// `Math.Round(x, MidpointRounding.AwayFromZero)`.
#[inline]
pub fn round_away(x: f64) -> f64 {
    x.round()
}

/// A .NET *custom* numeric format of a double with `min..=max` decimals, invariant culture:
/// `"0"` = (0, 0), `"0.0"` = (1, 1), `"0.#"` = (0, 1), `"0.##"` = (0, 2).
///
/// .NET first takes the value to 15 significant digits and then rounds that half away from zero,
/// so 45.25 → "45.3", 2422.5 → "2423", 2.675 → "2.68" and 0.15 → "0.2". Rust's `{:.N}` rounds the
/// exact binary value half to even ("45.2", "2422", "2.67", "0.1") — which is what .NET's
/// *standard* `F<n>` format does, so `F<n>` sites keep using `{:.N}`. A negative value keeps its
/// sign even when it rounds to zero ("-0", "-0.0"), as in .NET.
struct StackBuf<const N: usize> {
    buf: [u8; N],
    len: usize,
}

impl<const N: usize> std::fmt::Write for StackBuf<N> {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let bytes = s.as_bytes();
        if self.len + bytes.len() > N {
            return Err(std::fmt::Error);
        }
        self.buf[self.len..self.len + bytes.len()].copy_from_slice(bytes);
        self.len += bytes.len();
        Ok(())
    }
}

fn format_dotnet_digits(v: f64, digits: &[u8], point: usize, min: usize, max: usize) -> String {
    let int_raw = &digits[..point];
    let first_nonzero = int_raw.iter().position(|&d| d != 0).unwrap_or(int_raw.len());
    let int = &int_raw[first_nonzero..];
    let mut frac_len = max;
    while frac_len > min && digits[point + frac_len - 1] == 0 {
        frac_len -= 1;
    }
    let cap = usize::from(v.is_sign_negative()) + int.len().max(1) + if frac_len > 0 { 1 + frac_len } else { 0 };
    let mut s = String::with_capacity(cap);
    if v.is_sign_negative() {
        s.push('-');
    }
    if int.is_empty() {
        s.push('0');
    } else {
        for &d in int {
            s.push(char::from(b'0' + d));
        }
    }
    if frac_len > 0 {
        s.push('.');
        for &d in &digits[point..point + frac_len] {
            s.push(char::from(b'0' + d));
        }
    }
    s
}

pub fn dotnet_custom(v: f64, min: usize, max: usize) -> String {
    if v.is_nan() {
        return "NaN".into();
    }
    if v.is_infinite() {
        return if v > 0.0 { "∞".into() } else { "-∞".into() };
    }
    let max = max.max(min);
    // 15 significant digits: "d.dddddddddddddd" and a decimal exponent (at most 21 ASCII bytes).
    let mut sci_buf = StackBuf::<32> { buf: [0; 32], len: 0 };
    let _ = std::fmt::write(&mut sci_buf, format_args!("{:.14e}", v.abs()));
    let sci = std::str::from_utf8(&sci_buf.buf[..sci_buf.len]).unwrap_or("0e0");
    let (mantissa, exp) = sci.split_once('e').unwrap_or((sci, "0"));
    let exp: i64 = exp.parse().unwrap_or(0);
    let mut sig = [0u8; 16];
    let mut sig_len = 0usize;
    for b in mantissa.bytes() {
        if b.is_ascii_digit() && sig_len < sig.len() {
            sig[sig_len] = b - b'0';
            sig_len += 1;
        }
    }
    // `point` digits sit before the decimal point.
    let point = exp + 1;
    let leading_zeros = if point < 0 { (-point) as usize } else { 0 };
    let point_u = if point < 0 { 0 } else { point as usize };
    // Stack fast path: avoids all intermediate heap allocations for every practical number.
    let fits_stack = point >= -48 && point_u.checked_add(max).is_some_and(|n| n < 63) && leading_zeros + sig_len < 63;
    if fits_stack {
        // Reserve index 0 for a rounding carry out of the leading digit.
        let mut buf = [0u8; 64];
        let mut start = 1usize;
        buf[start + leading_zeros..start + leading_zeros + sig_len].copy_from_slice(&sig[..sig_len]);
        let mut len = leading_zeros + sig_len;
        let mut pt = point_u;
        let keep = pt + max;
        if keep < len {
            let up = buf[start + keep] >= 5;
            len = keep;
            if up {
                let mut i = len;
                loop {
                    if i == 0 {
                        start = 0;
                        buf[0] = 1;
                        len += 1;
                        pt += 1;
                        break;
                    }
                    i -= 1;
                    if buf[start + i] == 9 {
                        buf[start + i] = 0;
                    } else {
                        buf[start + i] += 1;
                        break;
                    }
                }
            }
        }
        if len < pt + max {
            buf[start + len..start + pt + max].fill(0);
            len = pt + max;
        }
        return format_dotnet_digits(v, &buf[start..start + len], pt, min, max);
    }

    // Heap fallback for extreme exponents (e.g. 1e300 / 1e-300).
    let mut digits = Vec::with_capacity(leading_zeros + sig_len);
    digits.resize(leading_zeros, 0);
    digits.extend_from_slice(&sig[..sig_len]);
    let mut pt = point_u;
    let keep = pt + max;
    if keep < digits.len() {
        let up = digits[keep] >= 5;
        digits.truncate(keep);
        if up {
            let mut i = digits.len();
            loop {
                if i == 0 {
                    digits.insert(0, 1);
                    pt += 1;
                    break;
                }
                i -= 1;
                if digits[i] == 9 {
                    digits[i] = 0;
                } else {
                    digits[i] += 1;
                    break;
                }
            }
        }
    }
    digits.resize(digits.len().max(pt + max), 0);
    format_dotnet_digits(v, &digits, pt, min, max)
}

/// `Math.Clamp` for integers that never panics: with inverted bounds the lower bound wins, which
/// is what a slider whose range collapsed would show.
#[inline]
pub fn clamp_i32(v: i32, lo: i32, hi: i32) -> i32 {
    if lo > hi { lo } else { v.clamp(lo, hi) }
}

/// When the operating system last started, in Unix seconds: now minus the uptime, so two readings
/// of one boot can differ by a second or so (compare with [`same_boot`]). `None` where the uptime
/// cannot be read. Windows' Fast Startup resumes a hibernated kernel, so its uptime carries on
/// across that kind of shutdown.
pub fn boot_time_unix_s() -> Option<i64> {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).ok()?.as_secs() as i64;
    Some(now - uptime_s()?)
}

/// True when two [`boot_time_unix_s`] readings name the same boot.
pub fn same_boot(a: i64, b: i64) -> bool {
    a > 0 && b > 0 && (a - b).abs() <= 120
}

#[cfg(windows)]
fn uptime_s() -> Option<i64> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetTickCount64() -> u64;
    }
    // SAFETY: no arguments and no preconditions; available on every supported Windows.
    Some((unsafe { GetTickCount64() } / 1000) as i64)
}

#[cfg(target_os = "linux")]
fn uptime_s() -> Option<i64> {
    let text = std::fs::read_to_string("/proc/uptime").ok()?;
    text.split_whitespace().next()?.parse::<f64>().ok().map(|s| s as i64)
}

#[cfg(not(any(windows, target_os = "linux")))]
fn uptime_s() -> Option<i64> {
    None
}

/// `Math.Clamp` for doubles that never panics (NaN passes through, as in .NET).
#[inline]
pub fn clamp_f64(v: f64, lo: f64, hi: f64) -> f64 {
    if v.is_nan() {
        return v;
    }
    if lo > hi { lo } else { v.max(lo).min(hi) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_matches_dotnet() {
        assert_eq!(round_even(2.5), 2.0);
        assert_eq!(round_even(3.5), 4.0);
        assert_eq!(round_even(-2.5), -2.0);
        assert_eq!(round_away(2.5), 3.0);
        assert_eq!(round_away(-2.5), -3.0);
        assert_eq!(round_even_to(1.25, 1), 1.2);
    }

    /// Pinned against .NET 10 on en-US (the audit's format probes, `docs/rust-port-audit.md`).
    #[test]
    fn custom_formats_match_dotnet() {
        let cases: &[(f64, usize, usize, &str)] = &[
            (45.25, 1, 1, "45.3"),
            (2422.5, 0, 0, "2423"),
            (1010.5, 0, 0, "1011"),
            (110.25, 1, 1, "110.3"),
            (0.15, 1, 1, "0.2"),
            (0.25, 0, 1, "0.3"),
            (2.675, 0, 2, "2.68"),
            (1.005, 0, 2, "1.01"),
            (9.995, 0, 2, "10"),
            (99.95, 1, 1, "100.0"),
            (0.95, 0, 0, "1"),
            (0.5, 0, 0, "1"),
            (-0.5, 0, 0, "-1"),
            (-2.5, 0, 0, "-3"),
            (-0.04, 0, 0, "-0"),
            (-0.04, 1, 1, "-0.0"),
            (0.04, 0, 1, "0"),
            (0.04, 0, 2, "0.04"),
            (0.0, 1, 1, "0.0"),
            (1e-7, 0, 2, "0"),
            (0.000123456, 1, 1, "0.0"),
            (11.994140625, 0, 1, "12"),
            (11.994140625, 0, 2, "11.99"),
            (15.9208984375, 0, 1, "15.9"),
            (12.125, 0, 2, "12.13"),
            (30.5, 0, 1, "30.5"),
            (1234567.891, 0, 0, "1234568"),
            (123456789.125, 0, 2, "123456789.13"),
            (1e15 + 0.5, 1, 1, "1000000000000000.0"),
        ];
        for &(v, min, max, want) in cases {
            assert_eq!(dotnet_custom(v, min, max), want, "{v} with {min}..{max} decimals");
        }
        assert_eq!(dotnet_custom(f64::NAN, 0, 0), "NaN");
    }

    #[test]
    fn clamp_never_panics() {
        assert_eq!(clamp_i32(5, 10, 0), 10);
        assert_eq!(clamp_i32(5, 0, 10), 5);
        assert!(clamp_f64(f64::NAN, 0.0, 1.0).is_nan());
    }
}
