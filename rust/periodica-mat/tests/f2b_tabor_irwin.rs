//! F2b: Tabor's rule for ductile metals only; plane-strain Irwin.

use std::path::Path;

use periodica_mat::{
    fill_derived, ingest, jsonc, MaterialRecord, PropertyId as P, PropertyTable, Source,
};

fn table(pairs: &[(P, f64)]) -> PropertyTable {
    let mut t = PropertyTable::new();
    for (p, v) in pairs {
        t.set(*p, *v, Source::Datasheet);
    }
    t
}

/// Loads one sheet by its path under the data root, never by file name alone.
fn sheet(rel: &str) -> MaterialRecord {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../src/periodica/data")
        .join(rel);
    let text = std::fs::read_to_string(&path).expect("sheet readable");
    let value: serde_json::Value = jsonc::from_str(&text).expect("sheet parses");
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .expect("file name");
    ingest(&value, name).expect("sheet ingests")
}

#[test]
fn ceramic_like_table_gets_no_uts_from_hardness() {
    let mut t = table(&[(P::HardnessVickers, 1500.0)]);
    fill_derived(&mut t);
    assert!(t.get(P::UltimateTensileStrength).is_none());
}

#[test]
fn steel_like_table_gets_both_tabor_directions() {
    let mut a = table(&[
        (P::UltimateTensileStrength, 440e6),
        (P::ElectricalResistivity, 1.4e-7),
    ]);
    fill_derived(&mut a);
    assert!((a.get(P::HardnessVickers).unwrap() - 3.0 * 440e6 / 9.80665e6).abs() < 1e-9);
    let mut b = table(&[(P::HardnessVickers, 200.0), (P::ElongationPct, 20.0)]);
    fill_derived(&mut b);
    assert!((b.get(P::UltimateTensileStrength).unwrap() - 200.0 * 9.80665e6 / 3.0).abs() < 1.0);
}

#[test]
fn elastomer_elongation_is_not_ductile_metal() {
    let mut t = table(&[(P::YieldStrength, 16e6), (P::ElongationPct, 500.0)]);
    fill_derived(&mut t);
    assert!(t.get(P::Hardness).is_none());
}

#[test]
fn stated_insulator_resistivity_overrides_elongation() {
    // Polymer-like: ductile by elongation, but the resistivity is an insulator's.
    let mut t = table(&[
        (P::YieldStrength, 50e6),
        (P::UltimateTensileStrength, 70e6),
        (P::ElongationPct, 30.0),
        (P::ElectricalResistivity, 1e14),
    ]);
    fill_derived(&mut t);
    assert!(t.get(P::Hardness).is_none(), "Hardness");
    assert!(t.get(P::HardnessVickers).is_none(), "HV");
}

#[test]
fn very_ductile_metal_keeps_tabor() {
    // Annealed austenitic steel: elongation above the elastomer bound, metallic resistivity.
    let mut t = table(&[
        (P::UltimateTensileStrength, 600e6),
        (P::ElongationPct, 70.0),
        (P::ElectricalResistivity, 7.2e-7),
    ]);
    fill_derived(&mut t);
    assert!((t.get(P::HardnessVickers).unwrap() - 3.0 * 600e6 / 9.80665e6).abs() < 1e-9);
}

#[test]
fn brittle_metal_gets_no_tabor() {
    let mut t = table(&[
        (P::UltimateTensileStrength, 200e6),
        (P::ElongationPct, 0.5),
        (P::ElectricalResistivity, 8.0e-7),
    ]);
    fill_derived(&mut t);
    assert!(t.get(P::HardnessVickers).is_none());
}

#[test]
fn timber_and_rubber_get_no_hardness() {
    for rel in [
        "derived/composites/Timber-C24.json",
        "derived/polymers/Rubber-Natural.json",
    ] {
        let r = sheet(rel);
        assert!(r.bulk.get(P::Hardness).is_none(), "{rel} Hardness");
        assert!(r.bulk.get(P::HardnessVickers).is_none(), "{rel} HV");
    }
}

#[test]
fn masonry_has_no_hardness_without_a_cited_ratio() {
    // Q1a item 4: no single H / f_c exists for a cohesive-frictional solid.
    for rel in [
        "derived/ceramics/Mortar-CementLime.json",
        "derived/ceramics/Brick-Clay.json",
    ] {
        let r = sheet(rel);
        assert!(r.bulk.get(P::Hardness).is_none(), "{rel} H");
        assert!(r.bulk.get(P::HardnessVickers).is_none(), "{rel} HV");
    }
}

#[test]
fn metal_sheets_keep_their_hardness_values_and_tags() {
    // (path, Hardness, HV, TensileStrength). HV is 3 * UTS / 9.80665e6 since Q1a item 3
    // (it was recorded at 5c70977 with UTS / 3.3).
    let cases = [
        (
            "derived/alloys/Steel-1018.json",
            1235637900.0,
            3.0 * 440e6 / 9.80665e6,
            440e6,
        ),
        (
            "derived/alloys/Aluminum-6061.json",
            931631750.0,
            3.0 * 310e6 / 9.80665e6,
            310e6,
        ),
        (
            "derived/alloys/Steel-B500B.json",
            1500e6,
            3.0 * 540e6 / 9.80665e6,
            540e6,
        ),
    ];
    for (rel, h, hv, ts) in cases {
        let t = sheet(rel).bulk;
        for (p, want) in [
            (P::Hardness, h),
            (P::HardnessVickers, hv),
            (P::TensileStrength, ts),
        ] {
            assert!(
                (t.get(p).unwrap() - want).abs() < 1e-6 * want,
                "{rel} {p:?}"
            );
            assert_eq!(t.source(p), Source::Estimated, "{rel} {p:?} tag");
        }
    }
}

#[test]
fn irwin_is_plane_strain_with_poisson_and_estimated_without() {
    let (k, e, nu) = (29.0e6_f64, 68.9e9_f64, 0.33_f64);
    let mut with = table(&[
        (P::FractureToughnessKic, k),
        (P::YoungsModulus, e),
        (P::PoissonsRatio, nu),
    ]);
    fill_derived(&mut with);
    let want = k * k * (1.0 - nu * nu) / e;
    assert!((with.get(P::Jic).unwrap() - want).abs() < 1e-9 * want);
    let mut without = table(&[(P::FractureToughnessKic, k), (P::YoungsModulus, e)]);
    fill_derived(&mut without);
    assert!((without.get(P::Jic).unwrap() - k * k / e).abs() < 1e-9 * (k * k / e));
    assert_eq!(without.source(P::Jic), Source::Estimated);
    // nu = 0.5 (incompressible) is a valid plane-strain input: the factor is 0.75.
    let mut half = table(&[
        (P::FractureToughnessKic, k),
        (P::YoungsModulus, e),
        (P::PoissonsRatio, 0.5),
    ]);
    fill_derived(&mut half);
    let want_half = 0.75 * k * k / e;
    assert!((half.get(P::Jic).unwrap() - want_half).abs() < 1e-9 * want_half);
}

/// Covestro Makrolon 2405 data sheet (UL Prospector copy, read): ball indentation
/// hardness 115 MPa, ISO 2039-1. It is a ball test, so it is the nearest measured
/// anchor for a Vickers-geometry estimate, not an identical scale.
const MAKROLON_BALL_HARDNESS_PA: f64 = 115.0e6;

/// Largest relative error the cavity-model hardness may show against the measurement.
/// Measured at the time of writing: 6.76 %; tighten, never loosen.
const CAVITY_HARDNESS_TOLERANCE: f64 = 0.07;

#[test]
fn polycarbonate_sheet_gets_a_derived_hardness_and_nonzero_friction() {
    let r = sheet("active/materials/Polycarbonate_Makrolon.json");
    let h = r.bulk.get(P::Hardness).expect("derived hardness");
    assert_eq!(r.bulk.source(P::Hardness), Source::Estimated);
    let err = (h - MAKROLON_BALL_HARDNESS_PA).abs() / MAKROLON_BALL_HARDNESS_PA;
    eprintln!("PC1 derived H = {h:.4e} Pa, measured 1.15e8 Pa, error {:.2} %", 100.0 * err);
    assert!(err <= CAVITY_HARDNESS_TOLERANCE, "error {err}");
    let y = r.bulk.get(P::YieldStrength).unwrap();
    let mu_adhesion = y / 3.0_f64.sqrt() / h;
    eprintln!("PC1 adhesion friction tau_j / H = {mu_adhesion:.4}");
    assert!(mu_adhesion > 0.0 && mu_adhesion.is_finite());
}

#[test]
fn measured_hardness_beats_the_cavity_estimate() {
    let mut t = table(&[
        (P::YieldStrength, 66.0e6),
        (P::YoungsModulus, 2.4e9),
        (P::PoissonsRatio, 0.38),
        (P::ElongationPct, 50.0),
        (P::Hardness, 90.0e6),
    ]);
    fill_derived(&mut t);
    assert_eq!(t.get(P::Hardness), Some(90.0e6));
    assert_eq!(t.source(P::Hardness), Source::Datasheet);
}
