//! A capture: the rows of one recording, in the ledger's fixture format.
//!
//! `CSI_DATA,<rssi>,<len>,<i>,<q>,…` -- the format of every fixture under
//! `rusty_esp_signal/.../tests/fixtures/csi`, of the Cuenca dataset, and of
//! what `rusty_esp_iroh-host`'s reference client writes as `csi.csv` from a
//! live W5 stream. A row may end with one more field, the frame's time in
//! seconds since the capture began (the Cuenca dataset's fourth scenario
//! writes one); when it is there it stamps the frame, and when it is not
//! the frame is stamped at the rate the recording was made at. Anything
//! else after the I/Q refuses the row.

use crate::prof::{self, Counter, Stage};
use rusty_esp_signal_core::esp_core::Micros;
use rusty_esp_signal_core::radar::csi_stream::{MAX_IQ, Sample};

/// One recording.
#[derive(Debug, Clone)]
pub struct Capture {
    /// Where it came from (a file name).
    pub name: String,
    /// Every row that parsed, in order.
    pub samples: Vec<Sample>,
    /// Rows that did not: wrong tag, a length that does not match its
    /// values, a value that is not an `i8`.
    pub rejected: usize,
}

/// Parse a capture. `layout` is the `csi_stream` tag the buffers were
/// captured with (the file does not say); `frame_us` the interval to stamp
/// frames at (20 000 for 50 Hz).
#[must_use]
pub fn parse(name: &str, text: &str, layout: u8, frame_us: u64) -> Capture {
    // `text` is valid UTF-8 already, so the only error cannot occur.
    parse_bytes(name, text.as_bytes(), layout, frame_us).unwrap_or_else(|_| Capture {
        name: name.to_owned(),
        samples: Vec::new(),
        rejected: 0,
    })
}

/// The error `read_to_string` gives for bytes that are not UTF-8, which is
/// what reading a capture has always returned for one.
fn not_utf8() -> crate::Error {
    crate::Error::Io(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        "stream did not contain valid UTF-8",
    ))
}

/// [`parse`] over raw bytes, without validating the whole file as UTF-8
/// first.
///
/// A capture is ASCII, and an ASCII line is parsed by [`row_ascii`], which
/// accepts exactly what [`row`] accepts on it (an oracle test holds that).
/// A line with any other byte is validated and parsed by [`row`], so a
/// capture that is not UTF-8 is refused exactly as `read_to_string` refused
/// it: a UTF-8 sequence cannot contain a newline, so validating line by line
/// is validating the file.
///
/// # Errors
///
/// [`crate::Error::Io`] (`InvalidData`) when the bytes are not UTF-8.
pub fn parse_bytes(name: &str, bytes: &[u8], layout: u8, frame_us: u64) -> crate::Result<Capture> {
    let _g = prof::scope(Stage::Parse);
    let mut samples = Vec::with_capacity(bytes.len() / 400);
    let mut rejected = 0usize;
    // A row as every exporter writes it is read in ONE pass, its end found
    // by reading it. Any other line is found with `memchr`'s vectorised
    // search and read the general way; the lines are exactly
    // `bytes.split(|&b| b == b'\n')`'s, the last one included.
    let mut start = 0usize;
    while start <= bytes.len() {
        let parsed = if let Some((row, used)) = plain_row(&bytes[start..]) {
            start += used;
            Some(row)
        } else {
            let end = memchr::memchr(b'\n', &bytes[start..]).map_or(bytes.len(), |i| start + i);
            let raw = &bytes[start..end];
            start = end + 1;
            if raw.is_ascii() {
                let line = trim_ascii(raw);
                if line.is_empty() {
                    continue;
                }
                row_ascii(line)
            } else {
                prof::add(Counter::Utf8Bytes, raw.len() as u64);
                let text = core::str::from_utf8(raw).map_err(|_| not_utf8())?;
                let line = text.trim();
                if line.is_empty() {
                    continue;
                }
                row(line)
            }
        };
        match parsed {
            Some((rssi, iq, n, t)) => {
                let at = match t {
                    Some(secs) => Micros((secs * 1e6).round() as u64),
                    None => Micros(frame_us * samples.len() as u64),
                };
                match Sample::from_iq(at, rssi, 0, layout, &iq[..n]) {
                    Ok(s) => samples.push(s),
                    Err(_) => rejected += 1,
                }
            }
            None => rejected += 1,
        }
    }
    prof::add(Counter::Rows, (samples.len() + rejected) as u64);
    Ok(Capture {
        name: name.to_owned(),
        samples,
        rejected,
    })
}

/// Read a capture from a file.
///
/// # Errors
///
/// [`crate::Error::Io`] when the file cannot be read or is not UTF-8.
pub fn read(path: &std::path::Path, layout: u8, frame_us: u64) -> crate::Result<Capture> {
    read_into(path, &mut Vec::new(), layout, frame_us)
}

/// [`read`] through the caller's buffer: the file's bytes are read into
/// `buf` (cleared first, grown to the file's size as `fs::read` sizes its
/// own) and parsed from there. A caller reading many files keeps one buffer
/// -- the bytes are only parsed, never kept -- instead of a fresh
/// megabyte-scale allocation per file, each of whose pages faults in on
/// first touch.
///
/// # Errors
///
/// As [`read`].
pub fn read_into(
    path: &std::path::Path,
    buf: &mut Vec<u8>,
    layout: u8,
    frame_us: u64,
) -> crate::Result<Capture> {
    {
        use std::io::Read;
        let _g = prof::scope(Stage::Parse);
        buf.clear();
        let mut f = std::fs::File::open(path)?;
        let hint = f
            .metadata()
            .map_or(0, |m| usize::try_from(m.len()).unwrap_or(0));
        buf.reserve_exact(hint);
        f.read_to_end(buf)?;
    }
    let name = path.file_name().map_or_else(
        || path.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    );
    parse_bytes(&name, buf, layout, frame_us)
}

/// What `char::is_whitespace` (and so `str::trim`) calls whitespace, within
/// ASCII: tab, line feed, vertical tab, form feed, carriage return, space.
/// Not `u8::is_ascii_whitespace`, which leaves out the vertical tab.
const fn is_space(b: u8) -> bool {
    matches!(b, b'\t' | b'\n' | 0x0B | 0x0C | b'\r' | b' ')
}

fn trim_ascii(mut s: &[u8]) -> &[u8] {
    while let [first, rest @ ..] = s {
        if !is_space(*first) {
            break;
        }
        s = rest;
    }
    while let [rest @ .., last] = s {
        if !is_space(*last) {
            break;
        }
        s = rest;
    }
    s
}

/// `i8::from_str`, on ASCII: an optional sign, at least one digit, nothing
/// else, in range.
fn parse_i8(f: &[u8]) -> Option<i8> {
    let (neg, digits) = match f.first()? {
        b'-' => (true, &f[1..]),
        b'+' => (false, &f[1..]),
        _ => (false, f),
    };
    if digits.is_empty() {
        return None;
    }
    let mut v: i32 = 0;
    for &d in digits {
        if !d.is_ascii_digit() {
            return None;
        }
        v = v * 10 + i32::from(d - b'0');
        if v > 128 {
            return None;
        }
    }
    let v = if neg { -v } else { v };
    i8::try_from(v).ok()
}

/// `usize::from_str` capped at `MAX_IQ`, on ASCII: an optional `+`, at least
/// one digit, nothing else. Anything above `MAX_IQ` is refused, as the
/// caller refuses it.
fn parse_len(f: &[u8]) -> Option<usize> {
    let digits = match f.first()? {
        b'+' => &f[1..],
        _ => f,
    };
    if digits.is_empty() {
        return None;
    }
    let mut v = 0usize;
    for &d in digits {
        if !d.is_ascii_digit() {
            return None;
        }
        v = v * 10 + usize::from(d - b'0');
        if v > MAX_IQ {
            return None;
        }
    }
    Some(v)
}

/// A row's RSSI, I/Q, how much of the I/Q it filled, and its time if it has
/// one.
type Row = (i8, [i8; MAX_IQ], usize, Option<f64>);

/// The row at the start of `rest` and the bytes it takes, its newline
/// included -- when it is written the plain way: the tag, then decimal
/// numbers of one to three digits with at most a minus sign, commas alone
/// between them, then `\n` or `\r\n`. `None` for anything else, which says
/// nothing about the line but that [`row_ascii`] or [`row`] must read it: a
/// row this accepts is one they accept, with the same values.
fn plain_row(rest: &[u8]) -> Option<(Row, usize)> {
    let mut p = rest.strip_prefix(b"CSI_DATA,")?;
    let rssi = plain_i8(&mut p)?;
    let mut n = 0usize;
    loop {
        let (&c, tail) = p.split_first()?;
        p = tail;
        if c == b',' {
            break;
        }
        if !c.is_ascii_digit() || n > MAX_IQ {
            return None;
        }
        n = n * 10 + usize::from(c - b'0');
    }
    // No values, or too many: not a frame, and not this function's call.
    if n == 0 || n > MAX_IQ {
        return None;
    }
    let mut iq = [0i8; MAX_IQ];
    let (last, all_but_last) = iq[..n].split_last_mut()?;
    for v in all_but_last {
        *v = plain_i8(&mut p)?;
    }
    // The last value ends the line, or a time follows it.
    let (value, len) = plain_number(p)?;
    *last = value;
    p = &p[len..];
    let mut t = None;
    if let Some(field) = p.strip_prefix(b",") {
        let (secs, len) = plain_seconds(field)?;
        prof::add(Counter::FieldParses, 1);
        t = Some(secs);
        p = &field[len..];
    }
    p = p.strip_prefix(b"\r").unwrap_or(p);
    p = p.strip_prefix(b"\n")?;
    Some(((rssi, iq, n, t), rest.len() - p.len()))
}

/// The time `field` starts with -- digits, or digits, a point and digits --
/// and its length: what `f64::from_str` gives for those bytes. `None` for a
/// longer or differently written one, which the general parser reads.
///
/// The digits are one integer over a power of ten. With fifteen digits or
/// fewer both are exact in an `f64`, so the one division rounds once, and is
/// the nearest `f64` to the decimal: the same bits (Clinger's fast path).
fn plain_seconds(field: &[u8]) -> Option<(f64, usize)> {
    const TENS: [f64; 16] = [
        1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
    ];
    let digits = |mut v: u64, from: usize| {
        let mut k = from;
        while let Some(d) = field.get(k).map(|b| b.wrapping_sub(b'0')) {
            if d > 9 || k == 16 {
                break;
            }
            v = v * 10 + u64::from(d);
            k += 1;
        }
        (v, k)
    };
    let (whole, point) = digits(0, 0);
    if point == 0 || point > 15 {
        return None;
    }
    if field.get(point) != Some(&b'.') {
        return Some((whole as f64, point));
    }
    let (value, end) = digits(whole, point + 1);
    let places = end - point - 1;
    if places == 0 || end == 16 && field.get(16).is_some_and(u8::is_ascii_digit) {
        return None;
    }
    Some((value as f64 / TENS.get(places)?, end))
}

/// The number at the start of `p` and the comma after it, both taken off
/// `p`.
#[inline(always)]
fn plain_i8(p: &mut &[u8]) -> Option<i8> {
    // The longest number and its comma, checked once.
    let &[a, b, c, d, e] = p.first_chunk()?;
    let (value, len) = if a == b'-' {
        let (v, len) = magnitude([b, c, d, e], 128)?;
        (v.wrapping_neg(), len + 1)
    } else {
        magnitude([a, b, c, d], 127)?
    };
    *p = &p[len..];
    Some(value as i8)
}

/// The one to three digits `f` starts with, `most` or less, and their length
/// with the comma that must follow. Each length has its own way out, so a
/// value pays for the digits it has and asks for its sign once.
#[inline(always)]
fn magnitude(f: [u8; 4], most: u32) -> Option<(u8, usize)> {
    let digit = |b: u8| Some(b.wrapping_sub(b'0')).filter(|&d| d < 10);
    let v = digit(f[0])?;
    if f[1] == b',' {
        return Some((v, 2));
    }
    let v = v * 10 + digit(f[1])?;
    if f[2] == b',' {
        return Some((v, 3));
    }
    let v = u32::from(v) * 10 + u32::from(digit(f[2])?);
    (v <= most && f[3] == b',').then_some((v as u8, 4))
}

/// The number of one to three digits, perhaps negative, that `p` starts
/// with, and its length, which is always less than `p`'s: a number at the
/// very end of the file is left to the general parser.
#[inline(always)]
fn plain_number(p: &[u8]) -> Option<(i8, usize)> {
    // The longest number and the byte after it, checked once.
    let p: &[u8; 5] = p.first_chunk()?;
    let neg = p[0] == b'-';
    let s = usize::from(neg);
    let digit = |k: usize| {
        let d = p[k].wrapping_sub(b'0');
        (d < 10).then_some(i32::from(d))
    };
    let mut v = digit(s)?;
    let mut len = s + 1;
    if let Some(d) = digit(s + 1) {
        v = v * 10 + d;
        len = s + 2;
        if let Some(d) = digit(s + 2) {
            v = v * 10 + d;
            len = s + 3;
        }
    }
    let v = if neg { -v } else { v };
    Some((i8::try_from(v).ok()?, len))
}

/// [`row`], for an ASCII line.
fn row_ascii(line: &[u8]) -> Option<Row> {
    let mut fields = line.split(|&b| b == b',');
    if fields.next()? != b"CSI_DATA" {
        return None;
    }
    let rssi = parse_i8(trim_ascii(fields.next()?))?;
    let n = parse_len(trim_ascii(fields.next()?))?;
    let mut iq = [0i8; MAX_IQ];
    for slot in iq.iter_mut().take(n) {
        *slot = parse_i8(trim_ascii(fields.next()?))?;
    }
    let t = match fields.next() {
        None => None,
        Some(f) => {
            prof::add(Counter::FieldParses, 1);
            let secs: f64 = core::str::from_utf8(trim_ascii(f)).ok()?.parse().ok()?;
            if !secs.is_finite() || secs < 0.0 {
                return None;
            }
            Some(secs)
        }
    };
    if fields.next().is_some() {
        return None;
    }
    Some((rssi, iq, n, t))
}

fn row(line: &str) -> Option<Row> {
    let mut fields = line.split(',');
    if fields.next()? != "CSI_DATA" {
        return None;
    }
    prof::add(Counter::FieldParses, 2);
    let rssi: i8 = fields.next()?.trim().parse().ok()?;
    let n: usize = fields.next()?.trim().parse().ok()?;
    if n > MAX_IQ {
        return None;
    }
    let mut iq = [0i8; MAX_IQ];
    prof::add(Counter::FieldParses, n as u64);
    for slot in iq.iter_mut().take(n) {
        *slot = fields.next()?.trim().parse().ok()?;
    }
    let t = match fields.next() {
        None => None,
        Some(f) => {
            let secs: f64 = f.trim().parse().ok()?;
            if !secs.is_finite() || secs < 0.0 {
                return None;
            }
            Some(secs)
        }
    };
    if fields.next().is_some() {
        return None;
    }
    Some((rssi, iq, n, t))
}

#[cfg(test)]
mod tests {
    use rusty_esp_signal_core::radar::csi_stream::TAG_C6_HT20_NATURAL;

    use super::*;

    /// The short way to a time gives `f64::from_str`'s bits, or declines.
    #[test]
    fn a_plain_time_is_the_std_parse_of_it() {
        let mut z = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = |n: u64| {
            z ^= z << 13;
            z ^= z >> 7;
            z ^= z << 17;
            z % n
        };
        let mut read = 0;
        for _ in 0..400_000 {
            let mut s = String::new();
            for _ in 0..next(9) {
                s.push(char::from(b'0' + next(10) as u8));
            }
            if next(8) != 0 {
                s.push('.');
            }
            for _ in 0..next(10) {
                s.push(char::from(b'0' + next(10) as u8));
            }
            let digits = s.len();
            s.push_str(["", "\n", "\r\n", "e3", ".", ",1"][next(6) as usize]);
            if let Some((v, len)) = plain_seconds(s.as_bytes()) {
                assert!(len <= digits, "{s:?}");
                assert_eq!(
                    v.to_bits(),
                    s[..len].parse::<f64>().unwrap().to_bits(),
                    "{s:?}"
                );
                assert!(!s[len..].starts_with(|c: char| c.is_ascii_digit()), "{s:?}");
                read += 1;
            }
        }
        assert!(read > 250_000, "{read}");
        for s in [
            "",
            ".",
            ".5",
            "5.",
            "-1",
            "+1",
            "inf",
            "NaN",
            "1234567890.1234567",
        ] {
            assert!(plain_seconds(s.as_bytes()).is_none(), "{s:?}");
        }
    }

    fn line(rssi: i8, v: i8) -> String {
        let mut s = format!("CSI_DATA,{rssi},128");
        for k in 0..128 {
            s.push_str(&format!(",{}", if k % 2 == 0 { v } else { 0 }));
        }
        s
    }

    #[test]
    fn rows_become_samples_stamped_at_the_frame_rate() {
        let text = format!("{}\n{}\n", line(-40, 10), line(-41, 11));
        let c = parse("x.csv", &text, TAG_C6_HT20_NATURAL, 20_000);
        assert_eq!(c.samples.len(), 2);
        assert_eq!(c.rejected, 0);
        assert_eq!(c.samples[1].at, Micros(20_000));
        assert_eq!(c.samples[1].rssi, -41);
        assert_eq!(c.samples[0].iq()[0], 10);
        assert_eq!(c.samples[0].layout, TAG_C6_HT20_NATURAL);
    }

    /// R6's oracle: the byte parser accepts exactly what the `str` parser
    /// accepts, field for field, over lines built from every case that
    /// matters -- signs, leading zeros, range edges, every whitespace
    /// `str::trim` removes, empty and extra fields, trailing times.
    #[test]
    fn the_byte_parser_accepts_exactly_what_the_str_parser_does() {
        let tokens = [
            "0", "7", "-7", "+7", "007", "-0", "+0", "127", "128", "-128", "-129", "300", "", "+",
            "-", "+-1", "1a", " 5", "5 ", "\t5", "\x0b5", "5\x0c", "\r5", " -12 ",
        ];
        let lens = ["4", "+4", "004", "3", "5", "0", "", "-4", "129", "4a"];
        let tails = [
            "", ",0.5", ",1e3", ",-1", ",nan", ",inf", ",0.5,9", ", 2.25 ", ",", ",x",
        ];
        let mut seed = 0x9E37_79B9_u64;
        let mut next = |m: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % m as u64) as usize
        };
        let mut checked = 0;
        for tag in ["CSI_DATA", "CSI_DAT", " CSI_DATA", "csi_data"] {
            for _ in 0..600 {
                let mut line = format!(
                    "{tag},{},{}",
                    tokens[next(tokens.len())],
                    lens[next(lens.len())]
                );
                for _ in 0..next(6) {
                    line.push(',');
                    line.push_str(tokens[next(tokens.len())]);
                }
                line.push_str(tails[next(tails.len())]);
                let trimmed = line.trim();
                let old = row(trimmed);
                let new = row_ascii(trim_ascii(line.as_bytes()));
                assert_eq!(
                    old.map(|r| (r.0, r.1, r.2, r.3.map(f64::to_bits))),
                    new.map(|r| (r.0, r.1, r.2, r.3.map(f64::to_bits))),
                    "{line:?}"
                );
                checked += 1;
            }
        }
        assert_eq!(checked, 2400);
    }

    /// The one-pass reader against the line-by-line one it stands before,
    /// over whole captures: plain rows, rows with times, and every damage a
    /// byte can do to one -- a value changed, a byte dropped, doubled or
    /// replaced, a file cut anywhere.
    #[test]
    fn the_one_pass_reader_reads_what_the_line_reader_does() {
        type Lines = (Vec<Sample>, usize);
        fn by_lines(bytes: &[u8]) -> Option<Lines> {
            let (mut samples, mut rejected) = (Vec::new(), 0);
            for raw in bytes.split(|&b| b == b'\n') {
                let line = core::str::from_utf8(raw).ok()?.trim();
                if line.is_empty() {
                    continue;
                }
                let Some((rssi, iq, n, t)) = row(line) else {
                    rejected += 1;
                    continue;
                };
                let at = match t {
                    Some(secs) => Micros((secs * 1e6).round() as u64),
                    None => Micros(20_000 * samples.len() as u64),
                };
                samples.push(Sample::from_iq(at, rssi, 0, 3, &iq[..n]).unwrap());
            }
            Some((samples, rejected))
        }
        let mut seed = 0x1234_5678_9ABC_DEF1_u64;
        let mut next = |m: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % m
        };
        let (mut read, mut plain, mut refused) = (0, 0, 0);
        for _ in 0..4000 {
            let mut text = String::new();
            for _ in 0..1 + next(3) {
                let n = [128, 128, 128, 104, 4, 2, 1, 0, 130][next(9) as usize];
                text.push_str(&format!("CSI_DATA,{},{n}", next(256) as i64 - 128));
                let wide = 1 + next(300);
                for _ in 0..n {
                    text.push_str(&format!(",{}", (next(wide) as i64 - wide as i64 / 2)));
                }
                match next(6) {
                    0 => text.push_str(&format!(",{}.{:03}", next(60), next(1000))),
                    1 => text.push_str(&format!(",{}", f64::from_bits(next(u64::MAX)))),
                    2 => text.push_str(&format!(",{}", next(1000))),
                    _ => {}
                }
                text.push_str(["\n", "\r\n", "\n\n", ""][next(4) as usize]);
            }
            let mut bytes = text.into_bytes();
            for _ in 0..next(3) {
                if bytes.is_empty() {
                    break;
                }
                let at = next(bytes.len() as u64) as usize;
                let with = b"0123456789-+,. \r\n\tx\xff"[next(20) as usize];
                match next(5) {
                    0 => bytes[at] = with,
                    1 => bytes.insert(at, with),
                    2 => {
                        bytes.remove(at);
                    }
                    3 => bytes.insert(at, bytes[at]),
                    _ => bytes.truncate(at.max(1)),
                }
            }
            plain += usize::from(plain_row(&bytes).is_some());
            let got = parse_bytes("x", &bytes, 3, 20_000).ok();
            let want = by_lines(&bytes);
            read += want.as_ref().map_or(0, |w| w.0.len());
            refused += want.as_ref().map_or(1, |w| w.1);
            assert_eq!(
                got.map(|c| (c.samples, c.rejected)),
                want,
                "{:?}",
                String::from_utf8_lossy(&bytes)
            );
        }
        assert!(
            plain > 800 && read > 1500 && refused > 500,
            "{plain} {read} {refused}"
        );
    }

    /// V10's oracle: the `memchr` line walk yields exactly `split`'s
    /// segments, for empty input, leading, trailing and doubled newlines.
    #[test]
    fn the_line_walk_is_split_on_newline() {
        for text in [
            "",
            "\n",
            "a",
            "a\n",
            "\na",
            "a\n\nb",
            "a\nb\n\n",
            "\n\n\n",
            "ab\ncd\nef",
        ] {
            let bytes = text.as_bytes();
            let mut got = Vec::new();
            let mut start = 0usize;
            for end in memchr::memchr_iter(b'\n', bytes).chain(core::iter::once(bytes.len())) {
                got.push(&bytes[start..end]);
                start = end + 1;
            }
            let want: Vec<&[u8]> = bytes.split(|&b| b == b'\n').collect();
            assert_eq!(got, want, "{text:?}");
        }
    }

    /// The whole-capture path: bytes and text parse to the same samples;
    /// a non-ASCII line goes the old way; bytes that are not UTF-8 are
    /// refused as reading them as text refused them.
    #[test]
    fn bytes_and_text_parse_alike_and_bad_utf8_is_refused() {
        let text = format!(
            "{}\r\n\n  {}\u{a0}\n{}\n",
            line(-40, 1),
            line(-41, 2),
            line(-42, 3)
        );
        let a = parse("x", &text, TAG_C6_HT20_NATURAL, 20_000);
        let b = parse_bytes("x", text.as_bytes(), TAG_C6_HT20_NATURAL, 20_000).unwrap();
        assert_eq!(a.samples, b.samples);
        assert_eq!(a.rejected, b.rejected);
        assert_eq!(a.samples.len(), 3, "the U+00A0 line trims like str::trim");
        let mut bad = line(-40, 1).into_bytes();
        bad.push(0xFF);
        assert!(parse_bytes("x", &bad, 0, 20_000).is_err());
    }

    #[test]
    fn a_trailing_time_stamps_the_frame() {
        let text = format!("{},0.023\n{},0.043\n", line(-40, 1), line(-40, 1));
        let c = parse("x.csv", &text, 0, 20_000);
        assert_eq!(c.rejected, 0);
        assert_eq!(c.samples[0].at, Micros(23_000));
        assert_eq!(c.samples[1].at, Micros(43_000));
    }

    #[test]
    fn a_row_that_lies_about_itself_is_counted_not_read() {
        let short = "CSI_DATA,-40,128,1,2,3";
        let long = format!("{},0.5,9", line(-40, 1));
        let bad = line(-40, 1).replacen(",1,", ",300,", 1);
        let text = format!("{short}\n{long}\n{bad}\nnot a row\n{}\n", line(-40, 1));
        let c = parse("x.csv", &text, 0, 20_000);
        assert_eq!(c.samples.len(), 1);
        assert_eq!(c.rejected, 4);
    }
}
