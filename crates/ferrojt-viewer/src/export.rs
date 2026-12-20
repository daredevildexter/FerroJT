//! Export one part of the scene as a GLB file.
//!
//! The viewer links the same `ferrojt` library that the `ferrojt` command line
//! tool is a thin wrapper around, so a part is written in-process, through the
//! exporter `ferrojt convert` uses. Nothing has to be shipped next to the
//! viewer and no second program is started.

use std::path::Path;

use anyhow::{Result, anyhow, bail};
use ferrojt::Model;
use ferrojt::model::Format;

/// Write the part at model node `node`, and everything below it, to `path`.
///
/// Only the finest level of detail of each shape is written, the same rule the
/// command line tool applies, and the part keeps its own coordinates. Returns the
/// number of triangles written.
pub fn export_glb(model: &Model, node: usize, path: &Path) -> Result<usize> {
    let part = model
        .extract_subtree(node, true)
        .ok_or_else(|| anyhow!("the part is not in the model"))?;
    let triangles = part.triangle_count();
    if triangles == 0 {
        bail!("this part has no geometry to export");
    }
    ferrojt::export::write_to_file(Format::Glb, &part, path)
        .map_err(|err| anyhow!("writing {}: {err}", path.display()))?;
    Ok(triangles)
}

/// A file name for the part called `name`.
///
/// Part names come from CAD systems and carry characters a file name cannot, so
/// everything but letters, digits and `-_.` becomes an underscore.
pub fn file_name_for(name: &str) -> String {
    // A CAD name often reads `bolt.prt;1;0`: the part is what comes before the
    // first semicolon.
    let stem = name.split(';').next().unwrap_or(name).trim();
    let stem = stem.strip_suffix(".prt").unwrap_or(stem);
    let cleaned: String = stem
        .chars()
        .take(80)
        .map(|c| {
            if c.is_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let cleaned = cleaned.trim_matches(|c| c == '_' || c == '.');
    if cleaned.is_empty() {
        "part.glb".to_owned()
    } else {
        format!("{cleaned}.glb")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cad_name_becomes_a_plain_file_name() {
        assert_eq!(file_name_for("bolt.prt;1;0"), "bolt.glb");
        assert_eq!(file_name_for("Cover plate (left)"), "Cover_plate__left.glb");
        assert_eq!(file_name_for(""), "part.glb");
        assert_eq!(file_name_for("???"), "part.glb");
    }
}
