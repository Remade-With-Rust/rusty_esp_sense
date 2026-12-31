//! The chip's per-frame kernels, computed on a host's vector unit.
//!
//! `rusty_esp_signal-core` turns a frame into amplitudes with an integer
//! square root per subcarrier, because a microcontroller has no fast float
//! one. This crate runs the same arithmetic on a home computer, where it was
//! over half the work of cutting a recording into windows. The kernels
//! here give the SAME integers -- each rounding argument is stated beside
//! its line and each kernel is held to the chip's own, value for value, by
//! an exhaustive or differential test -- from correctly rounded float
//! operations the compiler can do several lanes at a time.
//!
//! Nothing here changes what the device computes: `rusty_esp_signal-core`
//! is the definition, and the oracle.

use rusty_esp_signal_core::radar::csi::{Features, MAX_SUBCARRIERS};
use rusty_esp_signal_core::radar::csi_stream::{MAX_IQ, Sample, layout_of};

/// The sample's NORMALISED features, or `None` where
/// `Sample::features` refuses it: `features().ok()` then `normalised()`.
#[must_use]
pub(crate) fn normalised(s: &Sample) -> Option<Features> {
    let f = amplitudes(s)?;
    // At most 64 * 724; past the count every amplitude is zero.
    let total: u32 = f.amplitude.iter().map(|&a| u32::from(a)).sum();
    if total == 0 {
        // As `Features::normalised`: a silent frame is left as it is.
        return Some(f);
    }
    let mut out = Features {
        amplitude: [0; MAX_SUBCARRIERS],
        ..f
    };
    shares(
        &f.amplitude,
        f64::from(1024 * u32::from(f.count)) / f64::from(total),
        &mut out.amplitude,
    );
    Some(out)
}

/// `(a * 1024 * n / total).min(65 535)` in integers, for `scale` =
/// `1024 * n / total`.
///
/// The exact quotient is an integer or at least `1 / total` -- 1 / 46 336 or
/// more -- below the next one, and `a * scale` is within 1e-10 of it. Adding
/// 2^26 rounds to a multiple of 2^-26, so the bits above the fraction are the
/// floor, and the low sixteen of those are the value.
#[inline(never)]
fn shares(from: &[u16; MAX_SUBCARRIERS], scale: f64, to: &mut [u16; MAX_SUBCARRIERS]) {
    const TWO_26: f64 = 67_108_864.0;
    for (q, &a) in to.iter_mut().zip(from) {
        let share = f64::from(a) * scale;
        let share = if share < 65_535.0 { share } else { 65_535.0 };
        *q = ((share + TWO_26).to_bits() >> 26) as u16;
    }
}

/// `Sample::features`' amplitudes and count. The frame's mean and variance
/// are left zero, here and in [`normalised`]: the window, the detector and
/// the breathing estimator read neither.
fn amplitudes(s: &Sample) -> Option<Features> {
    let layout = layout_of(s.layout)?;
    if s.iq().len() < 2 * layout.entries || layout.count() > MAX_SUBCARRIERS {
        return None;
    }
    let mut every = [0u16; MAX_SUBCARRIERS];
    roots(&s.iq, &mut every);
    let mut f = Features {
        amplitude: [0; MAX_SUBCARRIERS],
        count: 0,
        mean: 0,
        variance: 0,
    };
    let mut n = 0;
    for r in layout.valid {
        f.amplitude[n..n + r.len()].copy_from_slice(&every[r.clone()]);
        n += r.len();
    }
    if n == 0 {
        return None;
    }
    f.count = n as u8;
    Some(f)
}

/// `isqrt(16 · (i² + q²))` for every entry of the buffer, valid or not.
///
/// The argument is at most 16 · 2 · 128² = 2¹⁹, exact in f32, and `sqrt` is
/// correctly rounded. The root of `k² - 1` is `1 / 2k` or more below `k`,
/// at least 6.9e-4 for `k` up to 724, so subtracting 0.4998 and rounding to
/// the nearest integer -- what adding 1.5 · 2²³ does -- is the floor. Every
/// possible argument is tested.
#[inline(never)]
fn roots(iq: &[i8; MAX_IQ], out: &mut [u16; MAX_SUBCARRIERS]) {
    for (a, p) in out.iter_mut().zip(iq.chunks_exact(2)) {
        *a = root(i32::from(p[0]), i32::from(p[1]));
    }
}

#[inline(always)]
fn root(im: i32, re: i32) -> u16 {
    let square = (16 * (im * im + re * re)) as f32;
    ((square.sqrt() - 0.4998) + 12_582_912.0).to_bits() as u16
}

#[cfg(test)]
mod tests {
    use rusty_esp_signal_core::esp_core::Micros;
    use rusty_esp_signal_core::radar::csi::isqrt;

    use super::*;

    /// xorshift64: the differential tests' inputs.
    pub(super) struct Rng(pub u64);
    impl Rng {
        pub(super) fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    #[test]
    fn the_root_is_the_chips_for_every_pair_of_bytes() {
        for im in -128..=127i32 {
            for re in -128..=127i32 {
                let want = isqrt((16 * (im * im + re * re)) as u32);
                assert_eq!(u32::from(root(im, re)), want, "{im} {re}");
            }
        }
    }

    /// Random samples at every scale, layout and length, silent frames and
    /// a single loud subcarrier included: the window's and detector's inputs
    /// are the chip's.
    #[test]
    fn normalised_is_the_chips() {
        let mut r = Rng(0x9E37_79B9_7F4A_7C15);
        for k in 0..20_000u64 {
            let shift = r.next() % 9;
            let mut iq = [0i8; MAX_IQ];
            for v in &mut iq {
                *v = ((r.next() as i8) >> shift.min(7)) * i8::from(shift < 8);
            }
            match k % 8 {
                0 => iq = [0; MAX_IQ],
                1 => {
                    iq = [0; MAX_IQ];
                    iq[(r.next() % 128) as usize] = r.next() as i8;
                }
                2 => iq = [if k % 16 == 2 { -128 } else { 127 }; MAX_IQ],
                _ => {}
            }
            let len = if k % 5 == 0 {
                (r.next() % 129) as usize
            } else {
                MAX_IQ
            };
            let s = Sample::from_iq(Micros(k), -40, 6, (r.next() % 6) as u8, &iq[..len]).unwrap();
            let want = s.features().ok().map(|f| f.normalised());
            let got = normalised(&s);
            assert_eq!(
                got.map(|f| (f.count, f.amplitude)),
                want.map(|f| (f.count, f.amplitude)),
                "{s:?}"
            );
        }
    }
}
