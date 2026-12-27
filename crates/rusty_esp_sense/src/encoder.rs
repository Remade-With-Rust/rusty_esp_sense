//! The encoder: a fixed random projection and a ReLU.
//!
//! Nothing here is learned. RuView's MM-Fi study found a random frozen
//! encoder within 2-4 points of a fully trained one (within 2 points across
//! subjects), and the reason is the whole story of channel-state sensing:
//! the representation does not transfer between people, rooms or radios,
//! the readout fitted where the device is does. So the encoder is a seed,
//! its weights regenerated identically on every machine from a generator
//! written here -- not a library's, whose sequence could change under a
//! version bump and silently change every model file.

use candle_core::{Device, Tensor};

use crate::prof::{self, Counter, Stage};

/// `splitmix64`: small, fast, and fixed by its definition.
#[derive(Debug, Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `(0, 1)`, never 0.
    fn unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    /// `n` weights: standard normals (Box-Muller, one of each pair) times
    /// `scale`, in f32.
    fn weights(&mut self, n: usize, scale: f64) -> Vec<f32> {
        let mut w = Vec::with_capacity(n);
        let mut pairs = [[0f64; BATCH]; 2];
        let mut near = [[0f32; BATCH]; 2];
        while w.len() < n {
            let take = (n - w.len()).min(BATCH);
            let [us, vs] = &mut pairs;
            for (u, v) in us.iter_mut().zip(vs).take(take) {
                (*u, *v) = (self.unit(), self.unit());
            }
            // Both ends of an interval the exact weight is inside: where they
            // round to the same f32, so does the weight.
            let undecided = normals_near(&pairs, scale, &mut near);
            let at = w.len();
            w.extend_from_slice(&near[0][..take]);
            if undecided {
                for (k, w) in w[at..].iter_mut().enumerate() {
                    if near[0][k].to_bits() != near[1][k].to_bits() {
                        *w = (normal(pairs[0][k], pairs[1][k]) * scale) as f32;
                    }
                }
            }
        }
        w
    }
}

/// Weights worked on together.
const BATCH: usize = 64;

/// A standard normal from two uniforms: the definition every weight is held
/// to, on this platform's `ln` and `cos`.
fn normal(u: f64, v: f64) -> f64 {
    (-2.0 * u.ln()).sqrt() * (core::f64::consts::TAU * v).cos()
}

/// How far, before `scale`, [`near_normal`] can be from [`normal`]. Its
/// polynomials err by 5.0e-14 (the sine) and 6.1e-15 (the logarithm), the
/// radius is under 8.7, and both sides' rounding is a few 1e-15.
const MARGIN: f64 = 1e-12;

/// `out[0]` and `out[1]`: each weight less and more than [`MARGIN`], rounded
/// to f32. Whether any pair differs.
#[inline(never)]
fn normals_near(pairs: &[[f64; BATCH]; 2], scale: f64, out: &mut [[f32; BATCH]; 2]) -> bool {
    let margin = MARGIN * scale;
    let [us, vs] = pairs;
    let [low, high] = out;
    let mut differ = 0u32;
    for (((&u, &v), lo), hi) in us.iter().zip(vs).zip(low).zip(high) {
        let x = near_normal(u, v) * scale;
        *lo = (x - margin) as f32;
        *hi = (x + margin) as f32;
        differ |= lo.to_bits() ^ hi.to_bits();
    }
    differ != 0
}

/// [`normal`] to within [`MARGIN`], from arithmetic the compiler can do two
/// or more lanes at a time; `ln` and `cos` are calls into the platform's
/// library, one value each.
#[inline(always)]
fn near_normal(u: f64, v: f64) -> f64 {
    // ln u = e ln 2 + ln m, m in [sqrt(1/2), sqrt 2), as 2 atanh of
    // s = (m - 1) / (m + 1), |s| < 0.172: s + s^3 times the polynomial in s^2
    // that errs least over that range, not the series cut short, which needs
    // two more terms.
    const SQRT_HALF: u64 = 0x3FE6_A09E_667F_3BCD;
    const EXPONENT: u64 = 0xFFF0_0000_0000_0000;
    const TWO_52: f64 = 4_503_599_627_370_496.0;
    let t = u.to_bits().wrapping_sub(SQRT_HALF);
    let m = f64::from_bits(u.to_bits().wrapping_sub(t & EXPONENT));
    // `t`'s exponent field is e, -54 or more: made
    // positive to shift, and read as a float by its place in 2^52's mantissa.
    let e = f64::from_bits((t.wrapping_add(64 << 52) >> 52) | TWO_52.to_bits()) - (TWO_52 + 64.0);
    let s = (m - 1.0) / (m + 1.0);
    let z = s * s;
    let series = 0.098_329_224_732_569_22;
    let series = series * z + 0.110_849_763_489_732_56;
    let series = series * z + 0.142_861_383_970_292;
    let series = series * z + 0.199_999_968_909_540_22;
    let series = series * z + 0.333_333_333_412_537_5;
    let ln = e * core::f64::consts::LN_2 + 2.0 * (s + s * z * series);
    // cos(2 pi v) = -sin(2 pi (1/4 - |v - 1/2|)): an angle within a quarter
    // turn of zero, its sine by the same kind of polynomial (Taylor's series
    // needs two more terms).
    let a = core::f64::consts::TAU * (0.25 - (v - 0.5).abs());
    let z = a * a;
    let series = 1.538_743_242_158_451_3e-10;
    let series = series * z - 2.502_846_228_637_568_8e-8;
    let series = series * z + 2.755_690_145_198_158e-6;
    let series = series * z - 1.984_126_601_088_496_6e-4;
    let series = series * z + 8.333_333_316_517_942e-3;
    let series = series * z - 0.166_666_666_664_023_2;
    let sin = a + a * z * series;
    -(-2.0 * ln).sqrt() * sin
}

/// The encoder.
#[derive(Debug, Clone)]
pub struct RandomFeatures {
    /// What generated it.
    pub seed: u64,
    /// Input width.
    pub input: usize,
    /// Output width.
    pub output: usize,
    w: Tensor,
    b: Tensor,
}

impl RandomFeatures {
    /// The encoder for `seed`: weights `N(0, 1/input)`, biases `U(-1, 1)`.
    ///
    /// # Errors
    ///
    /// A tensor error (only on allocation failure).
    pub fn new(seed: u64, input: usize, output: usize) -> crate::Result<Self> {
        let _g = prof::scope(Stage::EncoderGen);
        prof::add(Counter::RandomValues, (input * output + output) as u64);
        let mut g = SplitMix64(seed);
        let scale = 1.0 / (input.max(1) as f64).sqrt();
        let w = g.weights(input * output, scale);
        let b: Vec<f32> = (0..output).map(|_| (g.unit() * 2.0 - 1.0) as f32).collect();
        Ok(RandomFeatures {
            seed,
            input,
            output,
            w: Tensor::from_vec(w, (output, input), &Device::Cpu)?,
            b: Tensor::from_vec(b, output, &Device::Cpu)?,
        })
    }

    /// `relu(x · Wᵀ + b)` for `x` of shape `[n, input]`.
    ///
    /// # Errors
    ///
    /// A tensor error when `x` is not `[n, input]`.
    pub fn encode(&self, x: &Tensor) -> crate::Result<Tensor> {
        let _g = prof::scope(Stage::Encode);
        prof::add(
            Counter::EncodeMacs,
            (x.dim(0)? * self.input * self.output) as u64,
        );
        // The bias and the ReLU in place over the product: the same f32 add
        // and the same max with zero, per element, where the broadcast add
        // and relu each built another tensor the size of the product.
        let y = x.matmul(&self.w.t()?)?;
        let (_, width) = y.dims2()?;
        let b: Vec<f32> = self.b.to_vec1()?;
        // Biased and rectified in the product's own buffer: nothing else
        // holds this product, and writing it into a second buffer of the
        // same size (19 MB per fold) cost that buffer's allocation and its
        // first-touch page faults.
        crate::host::rewrite_f32(&y, |y| {
            for row in y.chunks_exact_mut(width.max(1)) {
                bias_relu(row, &b);
            }
        })?;
        Ok(y)
    }
}

/// `row[j] = max(row[j] + b[j], 0)`. Its own frame so the slices arrive
/// as non-aliasing parameters and the loop is packed.
#[inline(never)]
fn bias_relu(row: &mut [f32], b: &[f32]) {
    for (e, &bias) in row.iter_mut().zip(b) {
        *e = (*e + bias).max(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_seed_is_the_same_encoder_on_every_machine() {
        let a = RandomFeatures::new(7, 5, 3).unwrap();
        let b = RandomFeatures::new(7, 5, 3).unwrap();
        let c = RandomFeatures::new(8, 5, 3).unwrap();
        let v = |e: &RandomFeatures| e.w.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(v(&a), v(&b));
        assert_ne!(v(&a), v(&c));
        // The generator's first output is pinned: a change to it would
        // change every saved model's meaning.
        assert_eq!(SplitMix64(0).next_u64(), 0xE220_A839_7B1D_CDAF);
    }

    /// Every weight is, bit for bit, the one the platform's `ln` and `cos`
    /// give: over several seeds and scales, batch remainders included, and
    /// the approximation stays well inside the margin that decides when to
    /// ask them.
    #[test]
    fn weights_are_the_definitions_bit_for_bit() {
        for (seed, n, scale) in [
            (0x4A_414E_5553, 1024 * 56, 1.0 / 56f64.sqrt()),
            (0x4A_414E_5553, 200_000, 1.0 / 2800f64.sqrt()),
            (1, 64, 1.0),
            (2, 65, 1.0),
            (3, 1, 0.5),
            (4, 0, 0.5),
            (5, 1_000_003, 1.0),
        ] {
            let (mut a, mut b) = (SplitMix64(seed), SplitMix64(seed));
            let got = a.weights(n, scale);
            assert_eq!(got.len(), n);
            let mut worst = 0f64;
            for (k, w) in got.iter().enumerate() {
                let (u, v) = (b.unit(), b.unit());
                let want = normal(u, v);
                worst = worst.max((near_normal(u, v) - want).abs());
                assert_eq!(w.to_bits(), ((want * scale) as f32).to_bits(), "{k}");
            }
            assert!(worst < MARGIN / 2.0, "{worst:e}");
            assert_eq!(a.0, b.0, "the generator is left where it was");
        }
    }

    /// The uniforms' extremes, and the angles where the cosine is 0 and 1.
    #[test]
    fn the_approximation_holds_at_the_ends_of_the_range() {
        let tiny = 0.5 / (1u64 << 53) as f64;
        let half = core::f64::consts::FRAC_1_SQRT_2;
        let us = [
            tiny,
            3.0 * tiny,
            1e-9,
            0.25,
            half,
            half - 2e-16,
            0.75,
            1.0 - tiny,
            1.0,
        ];
        for u in us {
            for v in [tiny, 0.125, 0.25, 0.25 + tiny, 0.5, 0.75, 1.0 - tiny, 1.0] {
                let (got, want) = (near_normal(u, v), normal(u, v));
                assert!(
                    (got - want).abs() < MARGIN / 2.0,
                    "{u:e} {v:e}: {got} {want}"
                );
            }
        }
    }

    #[test]
    fn weights_have_the_stated_scale() {
        let e = RandomFeatures::new(1, 400, 400).unwrap();
        let w = e.w.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let n = w.len() as f64;
        let mean = w.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
        let var = w
            .iter()
            .map(|&x| (f64::from(x) - mean).powi(2))
            .sum::<f64>()
            / n;
        assert!(mean.abs() < 0.002, "{mean}");
        assert!(
            (var * 400.0 - 1.0).abs() < 0.02,
            "variance 1/input: {}",
            var * 400.0
        );
    }

    #[test]
    fn encoding_is_a_relu_of_the_projection() {
        let e = RandomFeatures::new(3, 4, 6).unwrap();
        let x = Tensor::from_vec(vec![1f32, -2.0, 0.5, 3.0], (1, 4), &Device::Cpu).unwrap();
        let y = e.encode(&x).unwrap().to_vec2::<f32>().unwrap();
        assert_eq!(y[0].len(), 6);
        assert!(y[0].iter().all(|&v| v >= 0.0));
    }
}
