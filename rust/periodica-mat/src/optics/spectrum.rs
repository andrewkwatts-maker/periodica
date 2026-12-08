//! Sampled spectra and the single spectrum-to-RGB conversion.

use super::xyz::{self, rgb_of_xyz};

/// A spectrum sampled at `bins.len()` evenly spaced wavelengths over `[lo, hi]` metres.
#[derive(Debug, Clone, PartialEq)]
pub struct Spectrum {
    pub lo: f64,
    pub hi: f64,
    pub bins: Vec<f64>,
}

impl Spectrum {
    /// Samples `f` (wavelength in metres) over the band; `bins` is raised to at least 2.
    pub fn sample(lo: f64, hi: f64, bins: usize, f: impl Fn(f64) -> f64) -> Self {
        let n = bins.max(2);
        let values = (0..n)
            .map(|i| f(lo + (hi - lo) * i as f64 / (n - 1) as f64))
            .collect();
        Self {
            lo,
            hi,
            bins: values,
        }
    }

    /// Samples a smooth positive `f` at nodes every `stride` bins from `lo` and fills the bins
    /// between by 4-point Lagrange interpolation of `ln f` (end intervals use the one-sided
    /// stencil). Node bins are exactly `f`. When `bins - 1` is not a multiple of `stride`,
    /// `f` is also evaluated at the one node past `hi` that closes the last interval. With
    /// fewer than 4 nodes, or a node not finite and positive, every bin is sampled directly,
    /// so the result is never an interpolation across a zero.
    pub fn sample_log_cubic(
        lo: f64,
        hi: f64,
        bins: usize,
        stride: usize,
        f: impl Fn(f64) -> f64,
    ) -> Self {
        let n = bins.max(2);
        let last = n - 1;
        let node_count = last.div_ceil(stride.max(1)) + 1;
        if stride < 2 || node_count < LAGRANGE_POINTS {
            return Self::sample(lo, hi, n, f);
        }
        let step = (hi - lo) / last as f64;
        let nodes: Vec<f64> = (0..node_count)
            .map(|k| f(lo + step * (k * stride) as f64))
            .collect();
        if nodes.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
            return Self::sample(lo, hi, n, f);
        }
        let logs: Vec<f64> = nodes.iter().map(|v| v.ln()).collect();
        let weights = lagrange_weights(stride);
        let mut values = Vec::with_capacity(node_count * stride);
        for (k, node) in nodes[..node_count - 1].iter().enumerate() {
            values.push(*node);
            let first = k.saturating_sub(1).min(node_count - LAGRANGE_POINTS);
            let stencil = &logs[first..first + LAGRANGE_POINTS];
            let table = &weights[(k - first) * (stride - 1)..][..stride - 1];
            values.extend(
                table
                    .iter()
                    .map(|w| w.iter().zip(stencil).map(|(w, l)| w * l).sum::<f64>().exp()),
            );
        }
        values.truncate(n);
        Self {
            lo,
            hi,
            bins: values,
        }
    }

    /// A constant spectrum.
    pub fn flat(lo: f64, hi: f64, bins: usize, value: f64) -> Self {
        Self::sample(lo, hi, bins, |_| value)
    }

    /// Linear interpolation; zero outside the band.
    pub fn at(&self, lambda: f64) -> f64 {
        self.at_scaled(lambda, self.bins_per_metre())
    }

    /// Bins per metre of wavelength, the factor `at_scaled` needs; hoists the division out of
    /// loops that read many wavelengths.
    fn bins_per_metre(&self) -> f64 {
        (self.bins.len().saturating_sub(1)) as f64 / (self.hi - self.lo)
    }

    /// `at` with the factor from `bins_per_metre` already computed.
    fn at_scaled(&self, lambda: f64, bins_per_metre: f64) -> f64 {
        if lambda < self.lo || lambda > self.hi || self.bins.len() < 2 {
            return 0.0;
        }
        let pos = (lambda - self.lo) * bins_per_metre;
        let i = (pos.floor() as usize).min(self.bins.len() - 2);
        let t = pos - i as f64;
        self.bins[i] * (1.0 - t) + self.bins[i + 1] * t
    }

    /// Trapezoid integral over wavelength in metres.
    pub fn integral(&self) -> f64 {
        let n = self.bins.len();
        let h = (self.hi - self.lo) / (n - 1) as f64;
        let inner: f64 = self.bins[1..n - 1].iter().sum();
        h * (inner + 0.5 * (self.bins[0] + self.bins[n - 1]))
    }
}

/// Interpolation points of the cubic sampler.
const LAGRANGE_POINTS: usize = 4;

/// Cubic Lagrange weights for the `stride - 1` bins inside an interval, for each stencil
/// position of the interval (first, second, third of the four nodes), in that order.
fn lagrange_weights(stride: usize) -> Vec<[f64; LAGRANGE_POINTS]> {
    (0..LAGRANGE_POINTS - 1)
        .flat_map(|slot| {
            (1..stride).map(move |off| lagrange_at(slot as f64 + off as f64 / stride as f64))
        })
        .collect()
}

/// The four cubic Lagrange weights on nodes `0..=3` at position `t`.
fn lagrange_at(t: f64) -> [f64; LAGRANGE_POINTS] {
    // direct-float: cubic Lagrange weights of the sampler, an interpolation rule not a model formula
    [
        -(t - 1.0) * (t - 2.0) * (t - 3.0) / 6.0,
        t * (t - 2.0) * (t - 3.0) / 2.0,
        -t * (t - 1.0) * (t - 3.0) / 2.0,
        t * (t - 1.0) * (t - 2.0) / 6.0,
    ]
}

/// Width in metres of the luminous band: the integral of the CIE y-bar over wavelength.
pub fn luminous_band_m() -> f64 {
    xyz::table().y_sum * 1e-9
}

/// Linear sRGB of a spectrum: CIE 1931 2-degree matching functions, then the sRGB
/// primaries, balanced so a flat spectrum of value `v` gives `[v, v, v]`.
/// This is the only spectrum-to-RGB conversion in the ecosystem.
pub fn spectrum_to_rgb(s: &Spectrum) -> [f64; 3] {
    let t = xyz::table();
    let mut acc = [0.0; 3];
    let scale = s.bins_per_metre();
    for (i, c) in t.cmf.iter().enumerate() {
        let v = s.at_scaled((xyz::LAMBDA_MIN_NM + i as f64) * 1e-9, scale);
        for (a, w) in acc.iter_mut().zip(c) {
            *a += v * w;
        }
    }
    let rgb = rgb_of_xyz([acc[0] / t.y_sum, acc[1] / t.y_sum, acc[2] / t.y_sum]);
    fit_gamut([
        rgb[0] / t.white[0],
        rgb[1] / t.white[1],
        rgb[2] / t.white[2],
    ])
}

const GAMUT_FLOOR: f64 = 1e-3;

/// Pulls an out-of-gamut colour toward its own mean until every channel is at least
/// `GAMUT_FLOOR` of the mean, keeping the mean fixed. In-gamut colours are unchanged.
fn fit_gamut(rgb: [f64; 3]) -> [f64; 3] {
    let mean = (rgb[0] + rgb[1] + rgb[2]) / 3.0;
    let min = rgb[0].min(rgb[1]).min(rgb[2]);
    let floor = GAMUT_FLOOR * mean;
    if mean <= 0.0 || min >= floor {
        return rgb;
    }
    let s = (floor - min) / (mean - min);
    rgb.map(|c| c + s * (mean - c))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_white_is_neutral() {
        let rgb = spectrum_to_rgb(&Spectrum::flat(300e-9, 900e-9, 601, 2.0));
        for c in rgb {
            assert!((c - 2.0).abs() < 1e-3, "{rgb:?}");
        }
    }

    #[test]
    fn integral_of_flat() {
        let s = Spectrum::flat(0.0, 2.0, 11, 3.0);
        assert!((s.integral() - 6.0).abs() < 1e-12);
    }

    #[test]
    fn log_cubic_reproduces_a_smooth_function_and_its_nodes() {
        let f = |x: f64| (0.5 * x - 0.01 * x * x).exp();
        let dense = Spectrum::sample(0.0, 40.0, 41, f);
        let cubic = Spectrum::sample_log_cubic(0.0, 40.0, 41, 10, f);
        for (i, (d, c)) in dense.bins.iter().zip(&cubic.bins).enumerate() {
            assert!((d - c).abs() <= 1e-12 * d, "bin {i}: {d} vs {c}");
            if i % 10 == 0 {
                assert_eq!(d.to_bits(), c.to_bits(), "node {i}");
            }
        }
    }

    #[test]
    fn log_cubic_closes_a_partial_last_interval_past_the_band() {
        let f = |x: f64| (0.02 * x).exp();
        let dense = Spectrum::sample(0.0, 40.0, 41, f);
        let cubic = Spectrum::sample_log_cubic(0.0, 40.0, 41, 7, f);
        assert_eq!(cubic.bins.len(), 41);
        for (d, c) in dense.bins.iter().zip(&cubic.bins) {
            assert!((d - c).abs() <= 1e-4 * d, "{d} vs {c}");
        }
    }

    #[test]
    fn log_cubic_samples_densely_across_a_zero_or_a_bad_layout() {
        let zero_node = |x: f64| if x < 15.0 { 0.0 } else { x };
        for (bins, stride) in [(41, 10), (41, 7), (41, 1), (31, 10), (41, 15)] {
            let dense = Spectrum::sample(0.0, 40.0, bins, zero_node);
            let cubic = Spectrum::sample_log_cubic(0.0, 40.0, bins, stride, zero_node);
            assert_eq!(dense, cubic, "bins {bins} stride {stride}");
        }
    }
}
