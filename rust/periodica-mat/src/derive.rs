//====== periodica/rust/periodica-mat/src/derive.rs ======//
//!copyright (c) 2025 Andrew Keith Watts. All rights reserved.
//!
//!This is the intellectual property of Andrew Keith Watts. Unauthorized
//!reproduction, distribution, or modification of this code, in whole or in part,
//!without the express written permission of Andrew Keith Watts is strictly prohibited.
//!
//!For inquiries, please contact AndrewKWatts@Gmail.com

//! # derive
//!
//! Fills gaps in a [`PropertyTable`] from exact physical relations between
//! properties that *are* present.
//!
//! ## Why this is needed
//!
//! The corpus is uneven. Electrical **resistivity** appears in 137 datasheets;
//! electrical **conductivity** in zero -- yet a game engine asking "how well
//! does this conduct" should not have to know which way round the data happens
//! to be stored. Likewise Young's modulus (81 files) and Poisson's ratio (90)
//! are common while bulk modulus (14) is rare, even though the first two
//! determine the third exactly for an isotropic solid.
//!
//! ## Rules of engagement
//!
//! - Every write goes through [`PropertyTable::set_if_better`], so a derived
//!   value can never overwrite a datasheet or user-override value. Derivation
//!   is therefore safe to re-run at any time.
//! - Each fill is stamped [`Source::Derived`] (an exact identity) or
//!   [`Source::Estimated`] (an empirical correlation) so the app can badge it
//!   and a careful consumer can reject correlations.
//! - Relations are applied to a fixpoint, because they cascade: `E` and `nu`
//!   give `G`, and `G` then satisfies other relations in turn.

use crate::property::PropertyId as P;
use crate::table::{PropertyTable, Source};

/// Whether Poisson's ratio is inside the stability interval of an isotropic solid.
///
/// The strain energy is positive definite when `K > 0` and `G > 0`, which is the open
/// interval `-1 < nu < 0.5` (Landau and Lifshitz, *Theory of Elasticity*, section 5).
/// At its ends the identities divide by zero (`1 + nu` at -1, `1 - 2 nu` at 0.5), and
/// beyond them they give a negative G or K.
pub(crate) fn nu_is_stable(nu: f64) -> bool {
    nu > -1.0 && nu < 0.5
}

/// Normal-incidence reflectance `((n-1)^2 + k^2) / ((n+1)^2 + k^2)`.
/// Needs `k` (exact, `Derived`) or a known `Transmittance` (k = 0, `Estimated`);
/// with n alone nothing says whether the material absorbs, so derive nothing.
fn fresnel_from_index(t: &mut PropertyTable) -> bool {
    let Some(nidx) = t.get(P::RefractiveIndexN) else {
        return false;
    };
    // With k the formula holds for any positive n; metals have n < 1 in the
    // visible. Without k, n < 1 means an absorbing medium, so k = 0 is wrong.
    let (k, src) = match (t.get(P::ExtinctionK), t.get(P::Transmittance)) {
        (Some(k), _) if k >= 0.0 && nidx > 0.0 => (k, Source::Derived),
        (None, Some(_)) if nidx >= 1.0 => (0.0, Source::Estimated),
        _ => return false,
    };
    let r = ((nidx - 1.0).powi(2) + k * k) / ((nidx + 1.0).powi(2) + k * k);
    t.set_if_better(P::Reflectance, r, src)
}

/// Vickers and Brinell numbers are kgf/mm^2: one kgf/mm^2 in Pa.
pub(crate) const KGF_MM2_PA: f64 = 9.80665e6;

/// Tabor's relation `H ~ 3 sigma` (D. Tabor, *The Hardness of Metals*, Oxford, 1951): the
/// mean pressure under a fully plastic indentation of a ductile metal is about 3 times
/// its flow stress. Factors reported for metals run from 2.6 to 3.0 (secondary sources;
/// the book was not read). The flow stress is the yield stress for a metal that does not
/// work harden and lies between yield and UTS for one that does. `UTS[MPa] ~ 3.3 HV` is
/// the same relation with HV in kgf/mm^2: `9.80665 / 3 = 3.269`, rounded.
pub(crate) const TABOR_CONSTRAINT_FACTOR: f64 = 3.0;

/// Upper bound on fixpoint passes. Every rule is monotone (it only ever fills
/// absent slots), so this terminates well before the bound; the cap exists to
/// satisfy the bounded-loop rule in CLAUDE.md.
const MAX_PASSES: usize = 8;

/// Apply every derivation rule until no further property can be filled.
///
/// Returns the number of properties added.
pub fn fill_derived(t: &mut PropertyTable) -> usize {
    fill_derived_with(t, DeriveGates::default())
}

/// Switches that close a rule family for records it does not describe.
/// The default leaves every family open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeriveGates {
    /// The isotropic elastic identities (E, G, K, nu) apply.
    pub isotropic_elastic: bool,
}

impl Default for DeriveGates {
    fn default() -> Self {
        Self {
            isotropic_elastic: true,
        }
    }
}

/// Category words (lower case) of materials that are anisotropic by class, so
/// one modulus and one Poisson's ratio do not fix the others.
const ANISOTROPIC_CLASS_WORDS: &[&str] = &[
    "wood",
    "timber",
    "laminate",
    "fibre composite",
    "fiber composite",
];

/// Above this Poisson's ratio `K = E / (3 (1 - 2 nu))` is ill-conditioned. The condition
/// number of K with respect to nu is `(nu / K) dK/dnu = 2 nu / (1 - 2 nu)`, which is 9 at
/// nu = 0.45: an error of 1 % in nu is an error of 9 % in K. The cut-off itself is a
/// choice with no reference; the owner decides it (decision 15 in
/// `docs/plan/playtow-sheets.md`).
const NU_ILL_CONDITIONED: f64 = 0.45;

fn is_anisotropic_class(category: Option<&str>) -> bool {
    let Some(c) = category else { return false };
    let c = c.to_lowercase();
    ANISOTROPIC_CLASS_WORDS.iter().any(|w| c.contains(w))
}

/// Gates for one record: closed for orthotropic records and for anisotropic
/// classes, where the isotropic identities would write wrong moduli.
pub fn gates_for(record: &crate::record::MaterialRecord) -> DeriveGates {
    let aniso = record.orthotropy.is_some() || is_anisotropic_class(record.category.as_deref());
    DeriveGates {
        isotropic_elastic: !aniso,
    }
}

/// [`fill_derived`] with some rule families closed by `gates`.
pub fn fill_derived_with(t: &mut PropertyTable, gates: DeriveGates) -> usize {
    let mut total = 0;
    for _ in 0..MAX_PASSES {
        let added = one_pass(t, gates);
        total += added;
        if added == 0 {
            break;
        }
    }
    total
}

fn one_pass(t: &mut PropertyTable, gates: DeriveGates) -> usize {
    let mut n = 0;
    n += electrical(t);
    if gates.isotropic_elastic {
        n += elastic(t);
        n += acoustic(t);
    }
    n += fracture(t);
    n += thermal(t);
    n += optical(t);
    n += hardness(t);
    n += crate::chains::interface_chains(t);
    n
}

/// Source for a value computed by an exact identity from `inputs`: `Derived`
/// when every input is measured or exact, `Estimated` when any input is itself
/// an estimate. An identity never launders an estimate into a `Derived` value.
fn inherit(t: &PropertyTable, inputs: &[P]) -> Source {
    if inputs.iter().any(|p| t.source(*p) == Source::Estimated) {
        Source::Estimated
    } else {
        Source::Derived
    }
}

/// Conductivity and resistivity are exact reciprocals.
fn electrical(t: &mut PropertyTable) -> usize {
    let mut n = 0;
    let rho = t.get(P::ElectricalResistivity);
    let sigma = t.get(P::ElectricalConductivity);

    // A stated conductivity of zero is not a measurement -- it is what %IACS
    // rounds to for any insulator. `demo_silicon_carbide` quotes both
    // `PercentIACS: 0` and a real resistivity; taking the zero at face value
    // would report an insulator as having no resistivity information at all,
    // and would divide by zero on the way back. Treat it as absent.
    if matches!(sigma, Some(s) if s <= 0.0) {
        t.clear(P::ElectricalConductivity);
    }

    if let Some(rho) = rho {
        let src = inherit(t, &[P::ElectricalResistivity]);
        if rho > 0.0 && t.set_if_better(P::ElectricalConductivity, 1.0 / rho, src) {
            n += 1;
        }
    }
    if let Some(sigma) = sigma {
        let src = inherit(t, &[P::ElectricalConductivity]);
        if sigma > 0.0 && t.set_if_better(P::ElectricalResistivity, 1.0 / sigma, src) {
            n += 1;
        }
    }
    n
}

/// Past [`NU_ILL_CONDITIONED`] an identity through `1 - 2 nu` is `Estimated`.
fn capped_near_incompressible(src: Source, nu: f64) -> Source {
    if nu > NU_ILL_CONDITIONED {
        Source::Estimated
    } else {
        src
    }
}

/// Isotropic-elasticity identities. Any two of `E`, `G`, `K`, `nu` determine
/// the rest. Each write inherits the weaker source of its inputs.
fn elastic(t: &mut PropertyTable) -> usize {
    let mut n = 0;
    let e = t.get(P::YoungsModulus);
    let g = t.get(P::ShearModulus);
    let k = t.get(P::BulkModulus);
    let nu = t.get(P::PoissonsRatio).filter(|v| nu_is_stable(*v));

    if let (Some(e), Some(nu)) = (e, nu) {
        let src = inherit(t, &[P::YoungsModulus, P::PoissonsRatio]);
        n += usize::from(t.set_if_better(P::ShearModulus, e / (2.0 * (1.0 + nu)), src));
        let k_src = capped_near_incompressible(src, nu);
        n += usize::from(t.set_if_better(P::BulkModulus, e / (3.0 * (1.0 - 2.0 * nu)), k_src));
    }
    if let (Some(g), Some(nu)) = (g, nu) {
        let src = inherit(t, &[P::ShearModulus, P::PoissonsRatio]);
        n += usize::from(t.set_if_better(P::YoungsModulus, 2.0 * g * (1.0 + nu), src));
    }
    if let (Some(k), Some(nu)) = (k, nu) {
        let src = inherit(t, &[P::BulkModulus, P::PoissonsRatio]);
        let e_src = capped_near_incompressible(src, nu);
        n += usize::from(t.set_if_better(P::YoungsModulus, 3.0 * k * (1.0 - 2.0 * nu), e_src));
    }
    if let (Some(e), Some(g)) = (e, g) {
        let src = inherit(t, &[P::YoungsModulus, P::ShearModulus]);
        let derived_nu = e / (2.0 * g) - 1.0;
        if g > 0.0 && nu_is_stable(derived_nu) {
            n += usize::from(t.set_if_better(P::PoissonsRatio, derived_nu, src));
        }
    }
    if let (Some(e), Some(k)) = (e, k) {
        let src = inherit(t, &[P::YoungsModulus, P::BulkModulus]);
        let derived_nu = (1.0 - e / (3.0 * k)) * 0.5;
        if k > 0.0 && nu_is_stable(derived_nu) {
            n += usize::from(t.set_if_better(P::PoissonsRatio, derived_nu, src));
        }
    }
    if let (Some(g), Some(k)) = (g, k) {
        let src = inherit(t, &[P::ShearModulus, P::BulkModulus]);
        let denom = 3.0 * k + g;
        if denom > 0.0 {
            n += usize::from(t.set_if_better(P::YoungsModulus, 9.0 * k * g / denom, src));
        }
    }
    n
}

/// Bulk-wave sound speeds, from the isotropic moduli and the density. Gated
/// with [`elastic`]: the formulas are isotropic identities.
///
/// - Shear: `sqrt(G / rho)`.
/// - Longitudinal, solid: `sqrt((K + 4G/3) / rho)`, the wave in an unbounded
///   medium (not the thin-rod speed `sqrt(E / rho)`). Closed when the sheet
///   states a `WaterContent` or `Porosity` above zero: in a fluid-saturated
///   solid the `E` and `nu` of a slow test are the drained frame's, and the
///   `K` from them is the drained bulk modulus, not the one a sound wave sees
///   (Gassmann 1951; Biot 1956). The shear modulus is the same drained or
///   saturated, so the shear speed stays open.
/// - Longitudinal, fluid: `sqrt(K / rho)` when `G` is absent and a dynamic
///   viscosity is present (viscosity marks a fluid). The pore gate does not
///   apply.
///
/// No input may be `Estimated`; a `Derived` input counts as known. Every
/// result is `Estimated`: a sheet's moduli are in general quasi-static and
/// isothermal, while the wave moves with the adiabatic moduli at its own
/// frequency. The two agree within a few percent in metals and dense ceramics
/// and differ by tens of percent in polymers. A speed stated in a sheet
/// outranks the estimate. With `K` and `rho` alone nothing is derived.
/// Nothing runs in reverse.
fn acoustic(t: &mut PropertyTable) -> usize {
    let pos = |v: Option<f64>| v.filter(|x| *x > 0.0);
    let Some(rho) = pos(t.get(P::Density)) else {
        return 0;
    };
    let g = pos(t.get(P::ShearModulus));
    let k = pos(t.get(P::BulkModulus));
    let known = |ps: &[P]| ps.iter().all(|p| t.source(*p) != Source::Estimated);
    let pores = |p: P| t.get(p).is_some_and(|x| x > 0.0);
    let saturated = pores(P::WaterContent) || pores(P::Porosity);
    let fluid = g.is_none() && t.get(P::DynamicViscosity).is_some();

    let mut speeds: Vec<(P, f64)> = Vec::new();
    if let Some(g) = g.filter(|_| known(&[P::ShearModulus, P::Density])) {
        speeds.push((P::SoundSpeedShear, (g / rho).sqrt()));
    }
    if let (Some(k), Some(g)) = (k, g) {
        if !saturated && known(&[P::BulkModulus, P::ShearModulus, P::Density]) {
            let v = ((k + 4.0 * g / 3.0) / rho).sqrt();
            speeds.push((P::SoundSpeedLongitudinal, v));
        }
    }
    if let (Some(k), true) = (k, fluid) {
        if known(&[P::BulkModulus, P::Density]) {
            speeds.push((P::SoundSpeedLongitudinal, (k / rho).sqrt()));
        }
    }
    speeds
        .into_iter()
        .filter(|(p, v)| t.set_if_better(*p, *v, Source::Estimated))
        .count()
}

/// Irwin's relation between the stress-intensity and energy formulations of
/// toughness, `G_IC = J_IC = K_IC^2 (1 - nu^2) / E` (plane strain, Irwin
/// 1957). It holds only for a linear-elastic crack, so the value is a
/// correlation: `Estimated`. `G_F` and `J_IC` are the same quantity in the
/// same units (`J_IC` is the initiation value, `G_F` the total), so each is
/// mirrored from the other as `Estimated`.
fn fracture(t: &mut PropertyTable) -> usize {
    let mut n = 0;
    let e = t.get(P::YoungsModulus).filter(|v| *v > 0.0);
    // The range includes the incompressible limit nu = 0.5 on purpose: `1 - nu^2` has no
    // singularity there (stability interval: Landau and Lifshitz, *Theory of Elasticity*,
    // section 5). K_IC is a plane-strain value: G = K^2 (1 - nu^2) / E. Without nu the
    // plane-stress form K^2 / E is used (still Estimated).
    let plane_strain = 1.0
        - t.get(P::PoissonsRatio)
            .filter(|nu| *nu > -1.0 && *nu <= 0.5)
            .map_or(0.0, |nu| nu * nu);
    if let (Some(kic), Some(e)) = (t.get(P::FractureToughnessKic), e) {
        let g = kic * kic * plane_strain / e;
        n += usize::from(t.set_if_better(P::Jic, g, Source::Estimated));
    }
    if let (Some(jic), Some(e)) = (t.get(P::Jic), e) {
        if jic > 0.0 {
            n += usize::from(t.set_if_better(
                P::FractureToughnessKic,
                (jic * e / plane_strain).sqrt(),
                Source::Estimated,
            ));
        }
    }
    if let Some(jic) = t.get(P::Jic) {
        n += usize::from(t.set_if_better(P::FractureEnergy, jic, Source::Estimated));
    }
    if let Some(gf) = t.get(P::FractureEnergy) {
        n += usize::from(t.set_if_better(P::Jic, gf, Source::Estimated));
    }
    n
}

/// `alpha = k / (rho * c_p)`.
fn thermal(t: &mut PropertyTable) -> usize {
    let mut n = 0;
    let (k, rho, cp) = (
        t.get(P::ThermalConductivity),
        t.get(P::Density),
        t.get(P::SpecificHeat),
    );
    if let (Some(k), Some(rho), Some(cp)) = (k, rho, cp) {
        let src = inherit(t, &[P::ThermalConductivity, P::Density, P::SpecificHeat]);
        let denom = rho * cp;
        if denom > 0.0 && t.set_if_better(P::ThermalDiffusivity, k / denom, src) {
            n += 1;
        }
    }
    n
}

/// Energy conservation across a surface, plus Fresnel reflectance from n and k.
fn optical(t: &mut PropertyTable) -> usize {
    let mut n = 0;
    let r = t.get(P::Reflectance);
    let tr = t.get(P::Transmittance);
    if let (Some(r), Some(tr)) = (r, tr) {
        let a = 1.0 - r - tr;
        let src = inherit(t, &[P::Reflectance, P::Transmittance]);
        if (0.0..=1.0).contains(&a) && t.set_if_better(P::Absorptance, a, src) {
            n += 1;
        }
    }
    // Emissivity is a thermal-band value and Absorptance a visible-band one,
    // so Kirchhoff's law is not applied between them.
    n += usize::from(fresnel_from_index(t));
    n
}

/// Metallic electrical resistivity bound (Ohm*m). 2.0e-6 Ohm m is 200 micro-ohm cm, the top
/// of the range (100 to 200 micro-ohm cm) where the resistivity of a metal saturates because
/// the electron mean free path has fallen to the interatomic spacing, the
/// Mott-Ioffe-Regel limit: Mooij (1973) and Fisk and Webb (1976), as reviewed by
/// N. E. Hussey, K. Takenaka and H. Takagi, "Universality of the Mott-Ioffe-Regel limit in
/// metals" (2004), arXiv:cond-mat/0404263. That review says the number is not sharply
/// defined and that some correlated metals exceed it.
const METALLIC_RESISTIVITY_MAX: f64 = 2.0e-6;

/// Elongation at break (%) between which a table counts as ductile: below the
/// lower bound the material is brittle; above the upper it is taken for an
/// elastomer unless a metallic resistivity says otherwise.
pub(crate) const DUCTILE_ELONGATION_PCT: (f64, f64) = (1.0, 60.0);

/// Whether the table shows ductile-metal behaviour, the domain of Tabor's
/// rules. A stated resistivity that is not metallic rules it out whatever the
/// elongation. A metallic resistivity makes it a metal, ductile unless a
/// stated elongation is below the lower bound. With no resistivity, a stated
/// elongation within [`DUCTILE_ELONGATION_PCT`] decides it. A table with
/// neither field is not taken for a metal.
pub(crate) fn shows_ductile_metal(t: &PropertyTable) -> bool {
    let (min_el, max_el) = DUCTILE_ELONGATION_PCT;
    let metallic = t
        .get(P::ElectricalResistivity)
        .map(|r| r > 0.0 && r < METALLIC_RESISTIVITY_MAX);
    match (t.get(P::ElongationPct), metallic) {
        (_, Some(false)) | (None, None) => false,
        (Some(el), Some(true)) => el >= min_el,
        (Some(el), None) => (min_el..=max_el).contains(&el),
        (None, Some(true)) => true,
    }
}

/// Tabor's hardness/strength relation ([`TABOR_CONSTRAINT_FACTOR`]), for ductile metals
/// only. Empirical, so `Estimated`.
fn hardness(t: &mut PropertyTable) -> usize {
    let mut n = 0;
    if !shows_ductile_metal(t) {
        return n;
    }
    if let Some(uts) = t.get(P::UltimateTensileStrength) {
        // HV is a kgf/mm^2 number: H = HV * KGF_MM2_PA ~ 3 * UTS.
        let hv = TABOR_CONSTRAINT_FACTOR * uts / KGF_MM2_PA;
        if hv > 0.0 && t.set_if_better(P::HardnessVickers, hv, Source::Estimated) {
            n += 1;
        }
    }
    if let Some(hv) = t.get(P::HardnessVickers) {
        let uts = hv * KGF_MM2_PA / TABOR_CONSTRAINT_FACTOR;
        if t.set_if_better(P::UltimateTensileStrength, uts, Source::Estimated) {
            n += 1;
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn nu_is_stable_is_the_open_interval() {
        assert!(!nu_is_stable(-1.0));
        assert!(nu_is_stable(-0.9999));
        assert!(nu_is_stable(0.0));
        assert!(nu_is_stable(0.49999));
        assert!(!nu_is_stable(0.5));
    }

    fn table(pairs: &[(P, f64)]) -> PropertyTable {
        let mut t = PropertyTable::new();
        for (p, v) in pairs {
            t.set(*p, *v, Source::Datasheet);
        }
        t
    }

    #[test]
    fn conductivity_is_the_reciprocal_of_resistivity() {
        // Copper: 1.68e-8 Ohm*m -> 5.95e7 S/m.
        let mut t = table(&[(P::ElectricalResistivity, 1.68e-8)]);
        fill_derived(&mut t);
        assert_relative_eq!(
            t.get(P::ElectricalConductivity).unwrap(),
            5.952e7,
            max_relative = 1e-3
        );
        assert_eq!(t.source(P::ElectricalConductivity), Source::Derived);
    }

    #[test]
    fn elastic_identities_match_a_real_datasheet() {
        // Aluminium 6061-T6 quotes E=68.9 GPa, nu=0.33, G=26 GPa, K=67.6 GPa.
        // Derive G and K from E and nu and check against the published values.
        let mut t = table(&[(P::YoungsModulus, 68.9e9), (P::PoissonsRatio, 0.33)]);
        fill_derived(&mut t);
        assert_relative_eq!(t.get(P::ShearModulus).unwrap(), 25.9e9, max_relative = 0.01);
        assert_relative_eq!(t.get(P::BulkModulus).unwrap(), 67.5e9, max_relative = 0.01);
    }

    #[test]
    fn elastic_derivation_is_self_consistent_both_ways() {
        let mut t = table(&[(P::ShearModulus, 79.3e9), (P::PoissonsRatio, 0.29)]);
        fill_derived(&mut t);
        let e = t.get(P::YoungsModulus).unwrap();
        // Steel-1018 publishes 200 GPa.
        assert_relative_eq!(e, 2.046e11, max_relative = 0.01);

        // Feeding E and G back must recover the same nu.
        let mut t2 = table(&[(P::YoungsModulus, e), (P::ShearModulus, 79.3e9)]);
        fill_derived(&mut t2);
        assert_relative_eq!(t2.get(P::PoissonsRatio).unwrap(), 0.29, max_relative = 1e-6);
    }

    #[test]
    fn irwin_relation_round_trips() {
        // K_IC = 29 MPa*sqrt(m), E = 68.9 GPa  ->  J_IC = K^2/E.
        let mut t = table(&[
            (P::FractureToughnessKic, 29.0e6),
            (P::YoungsModulus, 68.9e9),
        ]);
        fill_derived(&mut t);
        let jic = t.get(P::Jic).unwrap();
        assert_relative_eq!(jic, 29.0e6_f64.powi(2) / 68.9e9, max_relative = 1e-9);

        let mut back = table(&[(P::Jic, jic), (P::YoungsModulus, 68.9e9)]);
        fill_derived(&mut back);
        assert_relative_eq!(
            back.get(P::FractureToughnessKic).unwrap(),
            29.0e6,
            max_relative = 1e-9
        );
    }

    #[test]
    fn thermal_diffusivity_from_k_rho_cp() {
        // Steel-1018: k=51.9, rho=7870, cp=486  ->  ~1.36e-5 m^2/s.
        let mut t = table(&[
            (P::ThermalConductivity, 51.9),
            (P::Density, 7870.0),
            (P::SpecificHeat, 486.0),
        ]);
        fill_derived(&mut t);
        assert_relative_eq!(
            t.get(P::ThermalDiffusivity).unwrap(),
            1.357e-5,
            max_relative = 1e-3
        );
    }

    #[test]
    fn fresnel_reflectance_from_refractive_index() {
        // Soda-lime glass n=1.52 -> ~4.3 % reflectance at normal incidence.
        let mut t = table(&[(P::RefractiveIndexN, 1.52), (P::Transmittance, 0.9)]);
        fill_derived(&mut t);
        assert_relative_eq!(t.get(P::Reflectance).unwrap(), 0.0426, max_relative = 0.01);
        assert_eq!(t.source(P::Reflectance), Source::Estimated);
    }

    #[test]
    fn optical_energy_balance_closes() {
        let mut t = table(&[(P::Reflectance, 0.08), (P::Transmittance, 0.90)]);
        fill_derived(&mut t);
        assert_relative_eq!(t.get(P::Absorptance).unwrap(), 0.02, max_relative = 1e-9);
        assert!(t.get(P::Emissivity).is_none());
    }

    #[test]
    fn derivation_never_overwrites_datasheet_values() {
        // Al 6061-T6 publishes K=67.6 GPa; the identity would give ~67.5.
        // The published number must survive.
        let mut t = table(&[
            (P::YoungsModulus, 68.9e9),
            (P::PoissonsRatio, 0.33),
            (P::BulkModulus, 67.6e9),
        ]);
        fill_derived(&mut t);
        assert_eq!(t.get(P::BulkModulus), Some(67.6e9));
        assert_eq!(t.source(P::BulkModulus), Source::Datasheet);
    }

    #[test]
    fn unphysical_poisson_ratio_is_ignored() {
        // nu = 0.5 is incompressible: E/(3(1-2nu)) would divide by zero.
        let mut t = table(&[(P::YoungsModulus, 1.0e9), (P::PoissonsRatio, 0.5)]);
        fill_derived(&mut t);
        assert!(
            !t.has(P::BulkModulus),
            "must not produce an infinite bulk modulus"
        );
        for (p, v, _) in t.iter() {
            assert!(v.is_finite(), "{p:?} became non-finite");
        }
    }

    #[test]
    fn zero_resistivity_does_not_divide_by_zero() {
        let mut t = table(&[(P::ElectricalResistivity, 0.0)]);
        fill_derived(&mut t);
        assert!(!t.has(P::ElectricalConductivity));
    }

    #[test]
    fn derivation_is_idempotent() {
        let mut t = table(&[
            (P::YoungsModulus, 68.9e9),
            (P::PoissonsRatio, 0.33),
            (P::ElectricalResistivity, 1.856e-7),
            (P::Density, 2700.0),
            (P::SpecificHeat, 896.0),
            (P::ThermalConductivity, 167.0),
        ]);
        let first = fill_derived(&mut t);
        assert!(first > 0);
        let snapshot = t.clone();
        // A second run must be a no-op -- otherwise the fixpoint is unstable
        // and re-ingesting a record would keep mutating it.
        assert_eq!(fill_derived(&mut t), 0);
        assert_eq!(t, snapshot);
    }

    #[test]
    fn empty_table_derives_nothing() {
        let mut t = PropertyTable::new();
        assert_eq!(fill_derived(&mut t), 0);
        assert!(t.is_empty());
    }
}
