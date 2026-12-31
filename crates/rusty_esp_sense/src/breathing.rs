//! The on-chip breathing estimator, computed on a host's vector unit.
//!
//! [`Breathing`] is `rusty_esp_signal-core`'s `VitalsEstimator<200>` for a
//! configuration with no high-pass, which is what `VitalsConfig::breathing`
//! gives: the same decimation, the same twenty seconds, the same integers,
//! held to the original frame by frame in the tests below. Every second it
//! correlates each subcarrier with itself at 68 lags; the original sums
//! those products in 64 bits, which was four fifths of scoring a night here.

use rusty_esp_signal_core::radar::csi::{Features, MAX_SUBCARRIERS};
use rusty_esp_signal_core::radar::vitals::VitalsConfig;

/// Points in the window: twenty seconds at 10 Hz.
const POINTS: usize = 200;

/// The most lags the original correlates at.
const MAX_LAGS: usize = 128;

/// Products taken together.
const GROUP: usize = 32;

/// The most pairs multiplied at a lag: the window and zeros, whole groups.
const SPAN: usize = POINTS.next_multiple_of(GROUP);

/// What one estimate said.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Estimate {
    /// Tenths per minute.
    pub(crate) bpm_x10: u16,
    /// Permille.
    pub(crate) confidence: u16,
    /// Whether it is believed.
    pub(crate) accepted: bool,
}

/// `VitalsEstimator<200>` without a high-pass, for hosts.
pub(crate) struct Breathing {
    config: VitalsConfig,
    /// By subcarrier: a window is read whole every second, and written one
    /// point at a time.
    ring: [[i16; POINTS]; MAX_SUBCARRIERS],
    acc: [i32; MAX_SUBCARRIERS],
    acc_n: u16,
    count: u8,
    filled: usize,
    next: usize,
    since_update: u16,
}

impl Breathing {
    /// A cold estimator. `config.highpass` is not read.
    pub(crate) const fn new(config: VitalsConfig) -> Self {
        Breathing {
            config,
            ring: [[0; POINTS]; MAX_SUBCARRIERS],
            acc: [0; MAX_SUBCARRIERS],
            acc_n: 0,
            count: 0,
            filled: 0,
            next: 0,
            since_update: 0,
        }
    }

    /// One frame, already normalised; the estimate, when one is due.
    pub(crate) fn push(&mut self, f: &Features) -> Option<Estimate> {
        let n = usize::from(f.count).min(MAX_SUBCARRIERS);
        if n == 0 {
            return None;
        }
        if self.count != 0 && f.count != self.count {
            self.filled = 0;
            self.next = 0;
            self.acc = [0; MAX_SUBCARRIERS];
            self.acc_n = 0;
            self.since_update = 0;
        }
        self.count = f.count;
        for (a, &v) in self.acc[..n].iter_mut().zip(&f.amplitude[..n]) {
            *a += i32::from(v);
        }
        self.acc_n += 1;
        if self.acc_n < self.config.decim.max(1) {
            return None;
        }
        let d = i32::from(self.acc_n);
        for (series, a) in self.ring[..n].iter_mut().zip(&mut self.acc[..n]) {
            series[self.next] = (*a / d) as i16;
            *a = 0;
        }
        self.acc_n = 0;
        self.next = (self.next + 1) % POINTS;
        if self.filled < POINTS {
            self.filled += 1;
        }
        self.since_update += 1;
        if self.filled < POINTS || self.since_update < self.config.update_every.max(1) {
            return None;
        }
        self.since_update = 0;
        Some(self.estimate(n))
    }

    /// Subcarrier `sc`'s window, oldest first.
    fn series(&self, sc: usize) -> [i16; POINTS] {
        let mut x = [0i16; POINTS];
        let (newer, older) = self.ring[sc].split_at(self.next);
        x[..older.len()].copy_from_slice(older);
        x[older.len()..].copy_from_slice(newer);
        x
    }

    fn estimate(&self, n: usize) -> Estimate {
        const NONE: Estimate = Estimate {
            bpm_x10: 0,
            confidence: 0,
            accepted: false,
        };
        let (lo, hi) = self.config.band.lags(self.config.rate_hz);
        let hi = hi.min(POINTS - 2);
        // One lag past the band, for the parabola through the peak.
        let lags = hi + 1;
        if lo >= hi || lags > MAX_LAGS {
            return NONE;
        }
        // summed[lag - 1]: permille of correlation, over the subcarriers.
        let mut summed = [0i32; MAX_LAGS];
        let summed = &mut summed[..lags];
        let mut used = 0i32;
        for sc in 0..n {
            used += i32::from(correlate(&self.series(sc), summed));
        }
        if used == 0 {
            return NONE;
        }
        let at = |lag: usize| summed[lag - 1];
        let global = (2..=hi).map(at).max().unwrap_or(i32::MIN);
        let floor = if global > 0 {
            global - global * 15 / 100
        } else {
            global
        };
        // The first peak within 15 % of the highest; the highest when no lag
        // tops both its neighbours.
        let peak = |&lag: &usize| {
            let v = at(lag);
            v >= floor && v >= at(lag - 1) && v >= at(lag + 1)
        };
        let best = (2..=hi).find(peak).unwrap_or_else(|| {
            let mut best = 2;
            for lag in 3..=hi {
                if at(lag) > at(best) {
                    best = lag;
                }
            }
            best
        });
        let confidence = (at(best) / used).clamp(0, 1000) as u16;
        let (a, b, c) = (at(best - 1), at(best), at(best + 1));
        let bend = a - 2 * b + c;
        let delta_x16 = if bend < 0 {
            ((a - c) * 8 / bend).clamp(-8, 8)
        } else {
            0
        };
        let lag_x16 = (best as i32 * 16 + delta_x16).max(16) as u32;
        let bpm_x10 = (9600 * self.config.rate_hz + lag_x16 / 2) / lag_x16;
        Estimate {
            bpm_x10: bpm_x10.min(u32::from(u16::MAX)) as u16,
            confidence,
            accepted: best > lo && best < hi && confidence >= self.config.accept_permille,
        }
    }
}

/// Add one subcarrier's autocorrelation at every lag from 1, in permille of
/// its energy and corrected for the overlap, to `summed`. `false`, and
/// nothing added, when it never moved.
fn correlate(series: &[i16; POINTS], summed: &mut [i32]) -> bool {
    let sum: i32 = series.iter().map(|&v| i32::from(v)).sum();
    let mean = sum / POINTS as i32;
    // Zeros after the window: a lag multiplies whole groups of pairs, and
    // those past the overlap add nothing.
    let mut x = [0i16; SPAN + MAX_LAGS];
    for (d, &v) in x.iter_mut().zip(series) {
        *d = (i32::from(v) - mean).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
    }
    let Some(window) = x.first_chunk::<SPAN>() else {
        return false;
    };
    let energy: i64 = window.iter().map(|&v| i64::from(i32::from(v).pow(2))).sum();
    if energy <= 0 {
        return false;
    }
    // By Cauchy-Schwarz no sum of these products, whole or partial, is
    // larger than the energy: when that fits 32 bits, so do they all.
    let narrow = energy <= i64::from(i32::MAX);
    for ((total, lag), shifted) in summed.iter_mut().zip(1..).zip(x[1..].windows(SPAN)) {
        let overlap = POINTS - lag;
        let r = if narrow {
            dot(window, shifted, overlap)
        } else {
            dot_wide(window, shifted)
        };
        let overlap = overlap as i64;
        *total += (r * 1000 * POINTS as i64 / (overlap * energy)).clamp(-2000, 2000) as i32;
    }
    true
}

/// `Σ a·b` over the `overlap` pairs and the rest of their last group, where
/// no partial sum leaves 32 bits. A lag near the end of the band overlaps by
/// 132 of the 200 points: five groups, not seven.
///
/// Summed a group at a time: over a group of this fixed size the compiler
/// uses the processor's multiply-and-add of eight pairs, which it does not
/// find in one long sum. Four pairs a trip change nothing there; they are
/// for a build that is optimised for size and leaves loops scalar.
#[inline(never)]
fn dot(a: &[i16; SPAN], b: &[i16], overlap: usize) -> i64 {
    let pairs = overlap.next_multiple_of(GROUP).min(SPAN);
    let (a, b) = (&a[..pairs], &b[..pairs]);
    let mut s = 0i32;
    for (a, b) in a.chunks_exact(GROUP).zip(b.chunks_exact(GROUP)) {
        let (Some(a), Some(b)) = (a.first_chunk::<GROUP>(), b.first_chunk::<GROUP>()) else {
            break;
        };
        let mut group = 0i32;
        for k in 0..GROUP / 4 {
            let k = 4 * k;
            group = group
                .wrapping_add(product(a[k], b[k]))
                .wrapping_add(product(a[k + 1], b[k + 1]))
                .wrapping_add(product(a[k + 2], b[k + 2]))
                .wrapping_add(product(a[k + 3], b[k + 3]));
        }
        s = s.wrapping_add(group);
    }
    i64::from(s)
}

#[inline(always)]
fn product(a: i16, b: i16) -> i32 {
    i32::from(a) * i32::from(b)
}

/// `Σ a·b`, whatever they are.
#[cold]
#[inline(never)]
fn dot_wide(a: &[i16; SPAN], b: &[i16]) -> i64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| i64::from(i32::from(x) * i32::from(y)))
        .sum()
}

#[cfg(test)]
mod tests {
    use rusty_esp_signal_core::esp_core::Micros;
    use rusty_esp_signal_core::radar::vitals::VitalsEstimator;

    use super::*;

    /// Frame by frame against the chip's estimator: still rooms, breathing at
    /// several rates and depths, noise, silence, values that wrap the ring's
    /// `i16` and overflow a 32-bit sum, layouts that change, other rates.
    #[test]
    fn every_estimate_is_the_chips() {
        let mut seed = 0xD1B5_4A32_D192_ED03u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (mut estimates, mut accepted, mut wide) = (0, 0, 0);
        for run in 0..36u32 {
            let config = VitalsConfig::breathing([50, 50, 20, 7][(run % 4) as usize]);
            assert_eq!(config.highpass, 0);
            let mut chip = Box::new(VitalsEstimator::<POINTS>::new(config));
            let mut host = Box::new(Breathing::new(config));
            let mut count = [56usize, 52, 64, 1][(run / 4 % 4) as usize];
            let frame_hz = f64::from(config.decim.max(1)) * 10.0;
            for k in 0..(u32::from(config.decim.max(1)) * 420) {
                if next() % 4001 == 0 {
                    count = [8, 52, 56][(next() % 3) as usize];
                }
                let t = f64::from(k) / frame_hz;
                let breath = (std::f64::consts::TAU * (0.2 + f64::from(run % 7) * 0.05) * t).sin();
                let mut f = Features {
                    amplitude: [0; MAX_SUBCARRIERS],
                    count: count as u8,
                    mean: 0,
                    variance: 0,
                };
                for (sc, a) in f.amplitude[..count].iter_mut().enumerate() {
                    let noise = (next() % 64) as f64;
                    *a = match run % 6 {
                        0 => 1000 + sc as u16,
                        1 => (900.0 + 60.0 * breath + noise) as u16,
                        2 => {
                            (900.0 + 20.0 * breath * (1.0 + sc as f64 / 40.0) + noise / 4.0) as u16
                        }
                        3 => (900.0 + noise * 4.0) as u16,
                        4 => next() as u16,
                        _ => ((next() % 2) * 32_000 + (sc as u64 % 3) * 9_000) as u16,
                    };
                }
                let at = Micros(u64::from(k) * 20_000);
                let want = chip.push(&f, at).map(|v| Estimate {
                    bpm_x10: v.bpm_x10,
                    confidence: v.confidence,
                    accepted: v.accepted,
                });
                let got = host.push(&f);
                assert_eq!(got, want, "run {run} frame {k}");
                if let Some(e) = got {
                    estimates += 1;
                    accepted += u32::from(e.accepted);
                    let spread = |sc: usize| {
                        let x = host.series(sc);
                        let mean = x.iter().map(|&v| i64::from(v)).sum::<i64>() / 200;
                        x.iter().map(|&v| (i64::from(v) - mean).pow(2)).sum::<i64>()
                    };
                    wide += u32::from(spread(0) > i64::from(i32::MAX));
                }
            }
        }
        assert!(
            estimates > 400 && accepted > 60 && wide > 40,
            "{estimates} {accepted} {wide}"
        );
    }
}
