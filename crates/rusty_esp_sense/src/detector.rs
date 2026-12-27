//! The on-chip presence detector, computed on a host's vector unit.
//!
//! [`Detector`] is `rusty_esp_signal-core`'s `PresenceDetector<50>`: the same
//! window, the same integers, the same verdict on every frame, held to the
//! original frame by frame in the tests below. The original divides and
//! takes an integer square root per subcarrier per frame, which is right for
//! the chip and was over half the work of the fall bench here.

use rusty_esp_signal_core::esp_core::Micros;
use rusty_esp_signal_core::radar::csi::{Config, Features, MAX_SUBCARRIERS, isqrt64};

/// Frames in the detector's window: one second at 50 Hz.
const WINDOW: usize = 50;

/// Subcarriers worked on together.
const LANES: usize = 8;

/// `PresenceDetector<50>`, for hosts.
pub(crate) struct Detector {
    config: Config,
    ring: [[u16; MAX_SUBCARRIERS]; WINDOW],
    /// Per subcarrier, over the ring: the values' sum and their squares'.
    sum: [u32; MAX_SUBCARRIERS],
    squares: [u64; MAX_SUBCARRIERS],
    count: u8,
    filled: usize,
    next: usize,
    wander: u16,
    present: bool,
    last_motion: Micros,
}

impl Detector {
    /// A cold detector.
    pub(crate) const fn new(config: Config) -> Self {
        Detector {
            config,
            ring: [[0; MAX_SUBCARRIERS]; WINDOW],
            sum: [0; MAX_SUBCARRIERS],
            squares: [0; MAX_SUBCARRIERS],
            count: 0,
            filled: 0,
            next: 0,
            wander: 0,
            present: false,
            last_motion: Micros::ZERO,
        }
    }

    /// Whether the window has filled: before that the wander means nothing.
    pub(crate) const fn warm(&self) -> bool {
        self.filled >= WINDOW
    }

    /// The window's wander, permille.
    pub(crate) const fn wander(&self) -> u16 {
        self.wander
    }

    /// One frame, already normalised; whether somebody is present now.
    pub(crate) fn push(&mut self, f: &Features, now: Micros) -> bool {
        if f.count == 0 {
            return self.warm() && self.present;
        }
        if self.filled > 0 && f.count != self.count {
            // A different layout: start the window over. The ring and its
            // sums stay as they are -- they still agree with each other, and
            // no wander is read until every row has been replaced.
            self.filled = 0;
            self.next = 0;
            self.wander = 0;
            self.present = false;
        }
        self.count = f.count;
        let n = usize::from(f.count).min(MAX_SUBCARRIERS);
        // Whole groups of lanes. A lane at or past `n` is zero in every row
        // by the time the window is warm (normalised features are zero past
        // their count), and a zero lane adds nothing to the wander.
        let lanes = n.next_multiple_of(LANES);
        slide(
            &mut self.ring[self.next],
            &f.amplitude,
            &mut self.sum,
            &mut self.squares,
            lanes,
        );
        self.next = (self.next + 1) % WINDOW;
        if self.filled < WINDOW {
            self.filled += 1;
        }
        if self.filled < WINDOW {
            return false;
        }
        let total = wander_total(&self.sum, &self.squares, lanes)
            .unwrap_or_else(|| wander_total_exact(&self.sum, &self.squares, n));
        self.wander = (total / n as u32).min(u32::from(u16::MAX)) as u16;
        if self.wander >= self.config.on_permille {
            self.present = true;
            self.last_motion = now;
        } else if self.present
            && self.wander <= self.config.off_permille
            && now.0.saturating_sub(self.last_motion.0) >= self.config.hold.0
        {
            self.present = false;
        }
        self.present
    }
}

/// One row of the ring replaced, the sums carried: what leaves is taken off,
/// what arrives is added.
#[inline(never)]
fn slide(
    row: &mut [u16; MAX_SUBCARRIERS],
    new: &[u16; MAX_SUBCARRIERS],
    sum: &mut [u32; MAX_SUBCARRIERS],
    squares: &mut [u64; MAX_SUBCARRIERS],
    lanes: usize,
) {
    let sums = sum.iter_mut().zip(squares);
    for ((old, &new), (s, q)) in row.iter_mut().zip(new).zip(sums).take(lanes) {
        let (o, x) = (u32::from(*old), u32::from(new));
        *s = *s - o + x;
        *q = *q - u64::from(o * o) + u64::from(x * x);
        *old = new;
    }
}

/// The largest deviation the float form of [`permille`] is proven for.
const DEVIATION_LIMIT: f64 = 32_768.0;

/// The integer part of `x`, for `0 <= x < 2^26` that is an integer (give or
/// take the rounding of the few operations that made it) or more than 2^-27
/// short of the next one: adding 2^26 rounds to a multiple of 2^-26, and the
/// mask drops the fraction.
#[inline(always)]
fn whole(x: f64) -> f64 {
    const TWO_26: f64 = 67_108_864.0;
    const FRACTION: u64 = (1 << 26) - 1;
    f64::from_bits((x + TWO_26).to_bits() & !FRACTION) - TWO_26
}

/// One subcarrier's permille in the chip's integers -- its deviation in
/// sixteenths, `isqrt(256 * (W * squares - sum^2)) / W`, times 1000, over
/// sixteen means -- and that deviation, which the caller must check against
/// [`DEVIATION_LIMIT`].
///
/// Everything under the root is an integer below 2^44, exact in f64. Two
/// nested floors are one, `isqrt(y) / W = floor(sqrt(y) / W)`; `y` and
/// `(W * k)^2` are both multiples of 4, so a deviation below an integer `k`
/// is short of it by at least `4 / (2 * W * k) / W`, over 2^-27 for `k` up to
/// 32 768. The last quotient's denominator is at most `2 * 65 535`, so it is
/// short by 7e-6 or more. Both are what [`whole`] asks.
#[inline(always)]
fn permille(sum: f64, squares: f64) -> (f64, f64) {
    const W: f64 = WINDOW as f64;
    let mean = whole(sum * (1.0 / W));
    let deviation = (W * squares - sum * sum).sqrt() * (16.0 / W);
    let part = whole(whole(deviation) * (1000.0 / 16.0) / mean);
    // A silent subcarrier has no permille: the chip skips it.
    (if mean > 0.0 { part } else { 0.0 }, deviation)
}

/// Every subcarrier's permille, summed, or `None` when one deviates further
/// than the float form is proven for (no gain-normalised capture has).
#[inline(never)]
fn wander_total(
    sum: &[u32; MAX_SUBCARRIERS],
    squares: &[u64; MAX_SUBCARRIERS],
    lanes: usize,
) -> Option<u32> {
    let mut total = [0f64; LANES];
    let mut top = [0f64; LANES];
    let groups = sum.chunks_exact(LANES).zip(squares.chunks_exact(LANES));
    for (s, q) in groups.take(lanes / LANES) {
        for j in 0..LANES {
            let (part, deviation) = permille(f64::from(s[j]), exact(q[j]));
            total[j] += part;
            top[j] = if deviation > top[j] {
                deviation
            } else {
                top[j]
            };
        }
    }
    top.iter()
        .all(|&t| t < DEVIATION_LIMIT)
        .then(|| total.iter().sum::<f64>() as u32)
}

/// `v as f64` for `v < 2^52`, exactly: a sum of fifty squared `u16`s is.
#[inline(always)]
fn exact(v: u64) -> f64 {
    const TWO_52: f64 = 4_503_599_627_370_496.0;
    f64::from_bits(v | TWO_52.to_bits()) - TWO_52
}

/// [`wander_total`] in the chip's own integers.
#[cold]
#[inline(never)]
fn wander_total_exact(
    sum: &[u32; MAX_SUBCARRIERS],
    squares: &[u64; MAX_SUBCARRIERS],
    n: usize,
) -> u32 {
    let w = WINDOW as u64;
    let mut total = 0u32;
    for (&s, &q) in sum.iter().zip(squares).take(n) {
        let s = u64::from(s);
        let mean = s / w;
        if mean != 0 {
            let deviation = isqrt64(256 * (w * q - s * s)) / w;
            total += deviation as u32 * 1000 / (mean as u32 * 16);
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use rusty_esp_signal_core::radar::csi::{PresenceDetector, Verdict};

    use super::*;

    fn features(count: usize, mut value: impl FnMut(usize) -> u16) -> Features {
        let mut f = Features {
            amplitude: [0; MAX_SUBCARRIERS],
            count: count as u8,
            mean: 0,
            variance: 0,
        };
        for (k, a) in f.amplitude[..count].iter_mut().enumerate() {
            *a = value(k);
        }
        f
    }

    /// Frame by frame against the chip's detector: quiet rooms, walks, bursts,
    /// silent subcarriers, full-range values (the exact path), layouts that
    /// change mid-stream, and clocks that jump past the hold time.
    #[test]
    fn every_frame_reads_as_the_chips_detector_reads_it() {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (mut present, mut changes) = (0u32, 0u32);
        for run in 0..60u32 {
            let config = if run % 3 == 0 {
                Config::default()
            } else {
                Config::normalised_default()
            };
            let mut chip = PresenceDetector::<WINDOW>::new(config);
            let mut host = Detector::new(config);
            let mut at = 0u64;
            let mut count = 56usize;
            let mut last = false;
            for k in 0..700u32 {
                if next() % 211 == 0 {
                    count = [1, 7, 26, 52, 56, 64][(next() % 6) as usize];
                }
                let spread = match (k / 97 + run) % 6 {
                    0 => 1,
                    1 => 16,
                    2 => 90,
                    3 => 700,
                    4 => 3,
                    _ => 65_535,
                };
                let f = features(count, |sc| {
                    let noise = (next() % (spread + 1)) as u16;
                    if sc as u32 % 11 == run % 11 {
                        noise % 40 // a nearly silent subcarrier
                    } else if spread == 65_535 {
                        noise
                    } else {
                        1024 - spread as u16 / 2 + noise
                    }
                });
                at += if next() % 151 == 0 { 4_000_000 } else { 20_000 };
                let want = chip.push(&f, Micros(at));
                let got = host.push(&f, Micros(at));
                assert_eq!(host.warm(), chip.warm(), "run {run} frame {k}");
                assert_eq!(host.wander(), chip.wander(), "run {run} frame {k}");
                let want = matches!(want, Verdict::Present { .. });
                assert_eq!(got, want, "run {run} frame {k}");
                present += u32::from(got);
                changes += u32::from(got != last);
                last = got;
            }
        }
        assert!(present > 5_000 && changes > 60, "{present} {changes}");
    }

    /// The float form at the edges of its proof: radicands four either side
    /// of the square where a deviation becomes the next integer, up to the
    /// limit.
    #[test]
    fn a_deviation_just_short_of_an_integer_is_floored() {
        for k in 1..=32_768u64 {
            let square = (50 * k) * (50 * k);
            for y in [square - 4, square, square + 4] {
                let want = isqrt64(y) / 50;
                let got = whole((y as f64 / 256.0).sqrt() * (16.0 / 50.0));
                assert_eq!(got as u64, want, "{k} {y}");
            }
        }
    }
}
