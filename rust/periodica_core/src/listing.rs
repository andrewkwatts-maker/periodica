//!copyright (c) 2025 Andrew Keith Watts. All rights reserved.
//!
//!This is the intellectual property of Andrew Keith Watts. Unauthorized
//!reproduction, distribution, or modification of this code, in whole or in part,
//!without the express written permission of Andrew Keith Watts is strictly prohibited.
//!
//!For inquiries, please contact AndrewKWatts@Gmail.com

//! # listing
//!
//! Which names [`material_record`] accepts, and which sheet files are damaged.
//! Nothing here resolves a name: every candidate is put to [`material_record`].

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use periodica_mat::{jsonc, MaterialRecord, Tier};
use rayon::prelude::*;

use crate::data_loader::{self, DATA, MATERIAL_DIRS, MATERIAL_ROOTS};
use crate::get::Get;
use crate::record::material_record;

/// A sheet file that cannot be used: unreadable, not JSONC, or not an object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DamagedSheet {
    /// The file stem, the name the sheet would have been known by.
    pub name: String,
    /// The file.
    pub path: PathBuf,
    /// What is wrong with it.
    pub reason: String,
}

/// Every name [`material_record`] accepts with no scope, sorted, without
/// repeats: file stems, symbols and aliases as the data spells them.
///
/// [`material_record`] also answers other letter cases and surrounding spaces
/// of a listed name; those variants are not listed. Particles, amino acids and
/// other sheets without a bulk density are not listed, nor is a key that
/// several files of one tier contest. Formula specs are never accepted.
///
/// # Damaged files
///
/// The loader skips a file it cannot parse, so its stem would silently vanish.
/// Such a stem is listed here all the same, unless a healthy sheet answers to
/// it. [`material_record`] then fails for it, and [`damaged_sheets`] gives the
/// file and the reason. Symbols and aliases written inside an unparseable file
/// cannot be known, so they are not listed.
///
/// # Errors
///
/// The data root cannot be loaded (see [`material_record`]).
///
/// # Cost
///
/// Resolves every candidate on each call and re-reads the sheet files for
/// damage; nothing is cached, so hold on to the result.
pub fn material_names() -> Result<Vec<String>> {
    let damaged = damaged_sheets()?;
    let mut names: BTreeSet<String> = candidate_names()
        .into_par_iter()
        .filter(|name| material_record(name, None).is_ok())
        .collect();
    names.extend(
        damaged
            .into_iter()
            .map(|sheet| sheet.name)
            .filter(|name| !healthy_sheet_answers(name)),
    );
    Ok(names.into_iter().collect())
}

/// Every damaged sheet file under the loaded data root, sorted by name then
/// path. The files are read at the time of the call.
///
/// # Errors
///
/// The data root cannot be loaded or its tier list cannot be read.
pub fn damaged_sheets() -> Result<Vec<DamagedSheet>> {
    data_loader::ensure_loaded().context("damaged_sheets: loading the periodica data")?;
    let (root, rules) = {
        let hub = DATA.read();
        (hub.root.clone(), std::sync::Arc::clone(&hub.rules))
    };
    let root = root.context("damaged_sheets: no data root is loaded")?;
    let mut found: Vec<DamagedSheet> = sheet_dirs(&root)?
        .into_par_iter()
        .flat_map_iter(|dir| data_loader::sheet_files(&dir).unwrap_or_default())
        .filter_map(inspect)
        .filter(|sheet| !rules.is_placeholder(&sheet.name))
        .collect();
    found.sort_by(|a, b| (&a.name, &a.path).cmp(&(&b.name, &b.path)));
    Ok(found)
}

/// The stem of the file `record` was read from, where `record` is what
/// [`material_record`]`(name, None)` returned. `provenance.source` is the stem
/// only for an element joined from a bare symbol; otherwise it repeats `name`,
/// which may be a symbol or an alias.
///
/// # Errors
///
/// `name` has become contested or the joined record carries no source.
pub fn file_stem(name: &str, record: &MaterialRecord) -> Result<String> {
    if record.tier == Tier::Element {
        let joined = record.provenance.source.clone();
        return joined.with_context(|| format!("file_stem: {name:?} has no source"));
    }
    let name = name.trim();
    let entry = DATA.read().registry.lookup(name, None)?;
    Ok(entry.map_or_else(|| name.to_string(), |e| e.stem.clone()))
}

/// The directories the loader reads, each once.
fn sheet_dirs(root: &Path) -> Result<BTreeSet<PathBuf>> {
    let tiers = data_loader::tier_sources(root).context("damaged_sheets: tier list")?;
    let catalogue = MATERIAL_ROOTS
        .iter()
        .flat_map(|r| MATERIAL_DIRS.iter().map(move |d| root.join(r).join(d)));
    Ok(tiers
        .iter()
        .map(|t| root.join(&t.source))
        .chain(catalogue)
        .collect())
}

/// `Some` when the file at `path` is damaged.
fn inspect(path: PathBuf) -> Option<DamagedSheet> {
    let reason = match jsonc::from_path(&path) {
        Ok(value) if value.is_object() => return None,
        Ok(_) => "the root is not a JSON object".to_string(),
        Err(e) => e.to_string(),
    };
    let name = path.file_stem()?.to_str()?.to_string();
    Some(DamagedSheet { name, path, reason })
}

fn healthy_sheet_answers(name: &str) -> bool {
    Get(name, None).is_ok_and(|sheet| sheet.is_object())
}

/// Every exact registry key and catalogue stem.
fn candidate_names() -> BTreeSet<String> {
    let hub = DATA.read();
    let mut names: BTreeSet<String> = hub.registry.merged().keys().into_iter().collect();
    names.extend(hub.materials.iter().map(|kv| kv.key().clone()));
    names
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data_loader::reload_registry;
    use crate::record::tests::with_empty_registry;

    #[test]
    fn every_listed_name_resolves_and_non_materials_are_left_out() {
        with_empty_registry(|| {
            data_loader::ensure_loaded().expect("bundled corpus");
            let start = std::time::Instant::now();
            let names = material_names().expect("listing");
            println!("{} names in {:?}", names.len(), start.elapsed());
            println!("damaged: {:?}", damaged_sheets().expect("scan"));
            assert!(names.windows(2).all(|w| w[0] < w[1]), "sorted, no repeats");
            for name in &names {
                material_record(name, None).unwrap_or_else(|e| panic!("{name}: {e:#}"));
            }
            for listed in ["Steel-1018", "Aluminum_6061_T6", "Fe"] {
                assert!(names.iter().any(|n| n == listed), "{listed}");
            }
            for absent in ["Proton", "Tryptophan", "H2O"] {
                assert!(Get(absent, None).is_ok(), "{absent} is in the data");
                assert!(!names.iter().any(|n| n == absent), "{absent}");
            }
        });
    }

    #[test]
    fn the_file_stem_of_a_name_an_alias_and_a_joined_element() {
        with_empty_registry(|| {
            let stem = |name| file_stem(name, &material_record(name, None).unwrap()).unwrap();
            assert_eq!(stem("Steel-1018"), "Steel-1018");
            assert_eq!(stem("Granite_Westerly"), "Granite_Westerly");
            assert_eq!(stem("Fe"), "026_Fe");
            let dir = tempfile::tempdir().unwrap();
            write(dir.path(), "config/composition_rules.json", RULES);
            let sheet = r#"{"Aliases": ["Nick"], "Properties": {"Density_kgm3": 1}}"#;
            write(dir.path(), "derived/alloys/Full.json", sheet);
            reload_registry(dir.path()).unwrap();
            assert_eq!(stem("Nick"), "Full");
            assert_eq!(material_names().unwrap(), ["Full", "Nick"]);
        });
    }

    const RULES: &str = r#"{"tier_definitions": [], "derived_root": "derived"}"#;

    fn write(root: &Path, rel: &str, body: &str) {
        let path = root.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, body).unwrap();
    }

    #[test]
    fn a_damaged_file_is_listed_refused_and_explained() {
        with_empty_registry(|| {
            let dir = tempfile::tempdir().unwrap();
            let sheet = r#"{"Properties": {"Density_kgm3": 1234}}"#;
            write(dir.path(), "config/composition_rules.json", RULES);
            write(dir.path(), "derived/alloys/Good.json", sheet);
            write(dir.path(), "derived/alloys/Torn.json", "{\"Properties\": ");
            write(dir.path(), "derived/alloys/Listy.json", "[1, 2]");
            write(dir.path(), "active/materials/Good.json", "{");
            reload_registry(dir.path()).unwrap();

            assert_eq!(material_names().unwrap(), ["Good", "Listy", "Torn"]);
            assert!(material_record("Torn", None).is_err());
            assert!(material_record("Listy", None).is_err());
            let damaged = damaged_sheets().unwrap();
            let stems: Vec<&str> = damaged.iter().map(|d| d.name.as_str()).collect();
            assert_eq!(stems, ["Good", "Listy", "Torn"]);
            assert!(damaged[2].path.ends_with("Torn.json"));
            assert!(!damaged[2].reason.is_empty());
        });
    }
}
