//! Finding the part files an assembly refers to.
//!
//! A JT assembly names each part by file name through a partition node. The
//! name may carry a path from the machine that exported it (`C:\cad\p\a.jt`,
//! `./Children/a.jt`), which means nothing here, so a reference is matched by
//! its bare file name, ignoring case, against the `.jt` files found under the
//! folder of the assembly. That covers the usual layout, with the assembly in
//! one folder and its parts in a subfolder of it.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// How many folder levels below the assembly are searched.
const MAX_DEPTH: usize = 8;

/// Upper bound on the files looked at, so a pointer at a drive root cannot
/// stall the viewer.
const MAX_FILES: usize = 100_000;

/// The lookup key of a file name as an assembly stores it: the last component
/// of the path, lower case, with either kind of separator understood.
pub fn key_of(reference: &str) -> String {
    reference
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(reference)
        .trim()
        .to_lowercase()
}

/// Every `.jt` file below `dir`, keyed by [`key_of`] its name.
///
/// The walk goes level by level, so when two folders hold a file of the same
/// name the one nearer to `dir` wins.
pub fn index_folder(dir: &Path) -> HashMap<String, PathBuf> {
    let mut found = HashMap::new();
    let mut level = vec![dir.to_path_buf()];
    let mut seen = 0usize;
    for _ in 0..=MAX_DEPTH {
        let mut next = Vec::new();
        for folder in &level {
            let Ok(entries) = std::fs::read_dir(folder) else {
                continue;
            };
            let mut entries: Vec<_> = entries.flatten().collect();
            // A stable order keeps the choice between twins reproducible.
            entries.sort_by_key(|entry| entry.file_name());
            for entry in entries {
                seen += 1;
                if seen > MAX_FILES {
                    return found;
                }
                let path = entry.path();
                let Ok(kind) = entry.file_type() else {
                    continue;
                };
                if kind.is_dir() {
                    next.push(path);
                } else if is_jt(&path) {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    found.entry(key_of(&name)).or_insert(path);
                }
            }
        }
        if next.is_empty() {
            break;
        }
        level = next;
    }
    found
}

/// `true` for a file with the extension `jt`, in any case.
fn is_jt(path: &Path) -> bool {
    path.extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("jt"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    /// A scratch folder that removes itself.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(tag: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "ferrojt-resolve-{tag}-{}-{:?}",
                std::process::id(),
                std::thread::current().id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn a_reference_is_matched_by_its_bare_lower_case_name() {
        assert_eq!(key_of("Bolt.JT"), "bolt.jt");
        assert_eq!(key_of(r"C:\cad\parts\Bolt.jt"), "bolt.jt");
        assert_eq!(key_of("./Children/Bolt.jt"), "bolt.jt");
        assert_eq!(key_of("bolt.jt"), "bolt.jt");
    }

    #[test]
    fn parts_in_a_children_folder_are_found_from_the_assembly_folder() {
        let scratch = Scratch::new("layout");
        let parent = &scratch.0;
        fs::create_dir_all(parent.join("Children").join("deeper")).unwrap();
        fs::write(parent.join("assy.jt"), b"").unwrap();
        fs::write(parent.join("Children").join("Bolt.jt"), b"").unwrap();
        fs::write(parent.join("Children").join("deeper").join("nut.JT"), b"").unwrap();
        fs::write(parent.join("Children").join("notes.txt"), b"").unwrap();

        let index = index_folder(parent);
        assert_eq!(index.len(), 3);
        assert_eq!(index["bolt.jt"], parent.join("Children").join("Bolt.jt"));
        assert!(index.contains_key("nut.jt"));
        assert!(index.contains_key("assy.jt"));
        assert!(!index.contains_key("notes.txt"));
    }

    #[test]
    fn the_nearer_of_two_files_with_one_name_wins() {
        let scratch = Scratch::new("twins");
        let parent = &scratch.0;
        fs::create_dir_all(parent.join("a").join("b")).unwrap();
        fs::write(parent.join("a").join("b").join("p.jt"), b"").unwrap();
        fs::write(parent.join("a").join("p.jt"), b"").unwrap();

        assert_eq!(index_folder(parent)["p.jt"], parent.join("a").join("p.jt"));
    }
}
