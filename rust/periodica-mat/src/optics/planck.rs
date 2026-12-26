//! Black-body spectral radiance as an Arithma expression.

use std::sync::OnceLock;

use arithma_core::expression::compiled::CompiledExpr;
use arithma_core::ArithmaExpression as E;

use super::spectrum::{luminous_band_m, spectrum_to_rgb, Spectrum};
use super::xyz;
use super::{num, var};

const NM: f64 = 1e-9;

pub const PLANCK_H: f64 = 6.626_070_15e-34;
pub const LIGHT_C: f64 = 299_792_458.0;
pub const BOLTZMANN_K: f64 = 1.380_649e-23;
/// CIE maximum luminous efficacy `K_m` of photopic vision, lm/W.
pub const MAX_LUMINOUS_EFFICACY: f64 = 683.002;

/// `B(l, T) = 2 h c^2 / (l^5 (exp(h c / (l k T)) - 1))`, variables `l` (m) and `t` (K).
pub fn radiance_expr() -> E {
    let hc = PLANCK_H * LIGHT_C;
    let x = E::div(
        num(hc),
        E::mul(E::mul(var("l"), num(BOLTZMANN_K)), var("t")),
    );
    let denom = E::mul(E::pow(var("l"), num(5.0)), E::sub(E::exp(x), num(1.0)));
    E::div(num(2.0 * hc * LIGHT_C), denom)
}

/// Whether `(t, lambda)` is a valid point whose exponential does not overflow.
fn in_domain(t: f64, lambda: f64) -> bool {
    t > 0.0
        && lambda > 0.0
        && t.is_finite()
        && lambda.is_finite()
        && PLANCK_H * LIGHT_C / (lambda * BOLTZMANN_K * t) <= 700.0
}

/// The radiance expression compiled once over `[l, t]`; `None` only if Arithma refuses it.
fn radiance() -> Option<&'static CompiledExpr> {
    static COMPILED: OnceLock<Option<CompiledExpr>> = OnceLock::new();
    COMPILED
        .get_or_init(|| CompiledExpr::new(&radiance_expr(), &["l", "t"]).ok())
        .as_ref()
}

/// Radiance at a point already known to be in the domain; NaN if the expression is refused.
fn radiance_at(t: f64, lambda: f64) -> f64 {
    radiance()
        .and_then(|c| c.eval(&[lambda, t]).ok())
        .unwrap_or(f64::NAN)
}

/// Spectral radiance in W sr^-1 m^-3 at temperature `t` (K) and wavelength `lambda` (m).
/// Returns 0 where `h c / (lambda k T)` overflows the exponential (tiny `lambda T`) and for
/// non-positive or non-finite inputs, never NaN.
pub fn planck(t: f64, lambda: f64) -> f64 {
    if !in_domain(t, lambda) {
        return 0.0;
    }
    radiance_at(t, lambda)
}

/// The black-body spectrum over `[lo, hi]` metres in `bins` samples, through the one
/// compiled radiance expression (no per-sample allocation).
pub fn spectrum(t: f64, lo: f64, hi: f64, bins: usize) -> Spectrum {
    Spectrum::sample(lo, hi, bins, |l| planck(t, l))
}

/// Wavelength step in bins (1 nm each) between the exact radiance nodes of the visible
/// spectrum. Radiance is smooth in `ln`, so cubic interpolation between nodes 20 nm apart
/// stays within 2e-5 of the dense 1 nm spectrum from 1000 K up (see `visible_rgb_matches_dense`).
const VISIBLE_NODE_STRIDE: usize = 20;

/// The visible black body at the CIE table's 1 nm bins, radiance evaluated only at the nodes.
fn visible_spectrum(t: f64) -> Spectrum {
    let bins = (xyz::LAMBDA_MAX_NM - xyz::LAMBDA_MIN_NM) as usize + 1;
    Spectrum::sample_log_cubic(
        xyz::LAMBDA_MIN_NM * NM,
        xyz::LAMBDA_MAX_NM * NM,
        bins,
        VISIBLE_NODE_STRIDE,
        |l| planck(t, l),
    )
}

/// Visible black-body radiance per linear sRGB channel, in W sr^-1 m^-2, at `t` kelvin.
pub fn visible_rgb(t: f64) -> [f64; 3] {
    let band = luminous_band_m();
    spectrum_to_rgb(&visible_spectrum(t)).map(|c| c * band)
}

/// `K_m Y / (sigma T^4 / pi)` with `sigma / pi = 2 pi^4 k^4 / (15 h^3 c^2)`; variables `y`
/// (luminous radiance integral of `B y-bar`, W sr^-1 m^-2) and `t` (K).
pub fn efficacy_expr() -> E {
    let pi4 = std::f64::consts::PI.powi(4);
    let total = E::div(
        E::mul(num(2.0 * pi4), E::pow(E::mul(num(BOLTZMANN_K), var("t")), num(4.0))),
        E::mul(
            num(15.0),
            E::mul(E::pow(num(PLANCK_H), num(3.0)), E::pow(num(LIGHT_C), num(2.0))),
        ),
    );
    E::div(E::mul(num(MAX_LUMINOUS_EFFICACY), var("y")), total)
}

/// Luminous efficacy of a black body at `t` kelvin, lm per radiant watt over all wavelengths,
/// from the CIE table's y-bar at 1 nm. Zero where the visible radiance vanishes and for
/// non-positive or non-finite `t`, never NaN.
pub fn luminous_efficacy(t: f64) -> f64 {
    static COMPILED: OnceLock<Option<CompiledExpr>> = OnceLock::new();
    let radiance = visible_spectrum(t);
    let y: f64 = radiance
        .bins
        .iter()
        .zip(&xyz::table().cmf)
        .map(|(b, c)| b * c[1])
        .sum::<f64>()
        * NM;
    if !(y > 0.0 && y.is_finite()) {
        return 0.0;
    }
    COMPILED
        .get_or_init(|| CompiledExpr::new(&efficacy_expr(), &["y", "t"]).ok())
        .as_ref()
        .and_then(|c| c.eval(&[y, t]).ok())
        .filter(|v| v.is_finite())
        .unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The same integral summed bin by bin from the radiance expression.
    fn direct_efficacy(t: f64) -> f64 {
        let sigma = 5.670_374_419e-8;
        let y: f64 = xyz::table()
            .cmf
            .iter()
            .enumerate()
            .map(|(i, c)| planck(t, (xyz::LAMBDA_MIN_NM + i as f64) * NM) * c[1] * NM)
            .sum();
        MAX_LUMINOUS_EFFICACY * y / (sigma * t.powi(4) / std::f64::consts::PI)
    }

    #[test]
    fn efficacy_matches_a_direct_sum() {
        for t in [1000.0, 2700.0, 4000.0, 6500.0, 10000.0] {
            let (got, want) = (luminous_efficacy(t), direct_efficacy(t));
            assert!((got - want).abs() <= 1e-3 * want, "T={t} {got} vs {want}");
        }
    }

    /// Black-body efficacies of the ideal-radiator rows of the table at
    /// <https://en.wikipedia.org/wiki/Luminous_efficacy> (read 2026-12-27), given to 2-3 figures.
    #[test]
    fn efficacy_agrees_with_published_black_bodies() {
        for (t, published) in [(4000.0, 54.7), (7000.0, 95.0)] {
            let got = luminous_efficacy(t);
            assert!((got - published).abs() <= 0.005 * published, "T={t} {got} vs {published}");
        }
    }

    #[test]
    fn efficacy_rises_then_falls() {
        let rising: Vec<f64> = (0..=14).map(|i| luminous_efficacy(1500.0 + 250.0 * f64::from(i))).collect();
        assert!(rising.windows(2).all(|w| w[1] > w[0]), "{rising:?}");
        let falling: Vec<f64> = (0..=12).map(|i| luminous_efficacy(8000.0 + 1000.0 * f64::from(i))).collect();
        assert!(falling.windows(2).all(|w| w[1] < w[0]), "{falling:?}");
    }

    #[test]
    fn efficacy_is_zero_outside_the_domain() {
        for t in [0.0, -5.0, 1e-100, 1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(luminous_efficacy(t), 0.0, "T={t}");
        }
    }

    #[test]
    fn wien_peak() {
        for t in [3000.0, 5800.0, 9000.0] {
            let (mut best_l, mut best_v, mut l) = (0.0, 0.0, 100e-9);
            while l < 5e-6 {
                let v = planck(t, l);
                if v > best_v {
                    (best_l, best_v) = (l, v);
                }
                l += 1e-9;
            }
            let product = best_l * t;
            assert!(
                (product - 2.8978e-3).abs() / 2.8978e-3 < 0.005,
                "T={t} {product}"
            );
        }
    }

    #[test]
    fn red_hot_ordering() {
        let [r, g, b] = visible_rgb(1500.0);
        assert!(r > g && g > b && b > 0.0, "{r} {g} {b}");
    }

    #[test]
    fn stefan_boltzmann() {
        let t = 1000.0;
        let s = spectrum(t, 100e-9, 100e-6, 20_000);
        let total = s.integral();
        let sigma = 5.670_374_419e-8;
        let want = sigma * t.powi(4) / std::f64::consts::PI;
        assert!((total - want).abs() / want < 0.01, "{total} vs {want}");
    }
}

#[cfg(test)]
mod bits_tests {
    use super::*;

    /// The dense 1 nm spectrum, every bin from the radiance expression: the reference.
    fn dense_rgb(t: f64) -> [f64; 3] {
        let s = spectrum(t, 360e-9, 830e-9, 471);
        spectrum_to_rgb(&s).map(|c| c * luminous_band_m())
    }

    /// Cubic node interpolation reproduces the dense 471-bin result per channel to 1e-4.
    #[test]
    fn visible_rgb_matches_dense() {
        for t in [1000.0, 1500.0, 3000.0, 5800.0, 9000.0, 20000.0, 40000.0] {
            let (got, want) = (visible_rgb(t), dense_rgb(t));
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() <= 1e-4 * w, "T={t} {got:?} vs {want:?}");
            }
        }
    }

    #[test]
    fn spectrum_matches_planck_per_sample() {
        let s = spectrum(5800.0, 360e-9, 830e-9, 471);
        let n = s.bins.len();
        for (i, v) in s.bins.iter().enumerate() {
            let l = 360e-9 + (830e-9 - 360e-9) * i as f64 / (n - 1) as f64;
            assert_eq!(v.to_bits(), planck(5800.0, l).to_bits(), "bin {i}");
        }
    }
}
