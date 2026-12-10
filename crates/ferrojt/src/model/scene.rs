//! Scene hierarchy: model, scenes, nodes, transforms and instances.

use serde::{Deserialize, Serialize};

use super::{Aabb, Accessors, Material, Mesh, Primitive, Texture, Topology};

/// A rigid body transform: translation, rotation and scale.
///
/// Stored in the JT convention (right handed, counter clockwise rotations,
/// quaternion as `x, y, z, w`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Transform {
    /// Translation in model units.
    pub translation: [f32; 3],
    /// Rotation quaternion, `x, y, z, w`.
    pub rotation: [f32; 4],
    /// Non uniform scale.
    pub scale: [f32; 3],
}

impl Default for Transform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Transform {
    /// The identity transform.
    pub const IDENTITY: Transform = Transform {
        translation: [0.0; 3],
        rotation: [0.0, 0.0, 0.0, 1.0],
        scale: [1.0; 3],
    };

    /// A pure translation.
    pub fn translated(translation: [f32; 3]) -> Self {
        Self {
            translation,
            ..Self::IDENTITY
        }
    }

    /// `true` if this transform leaves coordinates unchanged.
    pub fn is_identity(&self) -> bool {
        self.translation == [0.0; 3]
            && self.rotation == [0.0, 0.0, 0.0, 1.0]
            && self.scale == [1.0; 3]
    }
}

/// Key in [`Node::extras`] under which a reader records the name of the file a
/// node stands for, when the node's content is stored outside the file read.
pub const EXTERNAL_FILE_KEY: &str = "external_file";

/// A reference to a mesh, possibly with per instance overrides.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Instance {
    /// Index into [`Model::meshes`].
    pub mesh: usize,
    /// Optional index into [`Model::materials`] overriding the primitive's own.
    pub material: Option<usize>,
    /// Visibility / LOD weight in `[0, 1]`.
    pub lod_bias: f32,
}

/// A node in the scene graph.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Node {
    /// Display name from the source file.
    pub name: Option<String>,
    /// Node kind, free form so readers can carry source specific types.
    pub kind: Option<String>,
    /// Transform relative to the parent node.
    pub transform: Transform,
    /// Geometry drawn at this node.
    pub instances: Vec<Instance>,
    /// Child node indices.
    pub children: Vec<usize>,
    /// Local space bounds, when known.
    pub bounds: Option<Aabb>,
    /// Source specific metadata.
    pub extras: Option<serde_json::Value>,
}

impl Default for Node {
    fn default() -> Self {
        Self {
            name: None,
            kind: None,
            transform: Transform::IDENTITY,
            instances: Vec::new(),
            children: Vec::new(),
            bounds: None,
            extras: None,
        }
    }
}

impl Node {
    /// A named node with an identity transform.
    pub fn named(name: impl Into<String>) -> Self {
        Self {
            name: Some(name.into()),
            ..Self::default()
        }
    }
}

/// A named root set of nodes.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Scene {
    /// Scene name.
    pub name: Option<String>,
    /// Root node indices.
    pub roots: Vec<usize>,
}

/// A complete model: nodes, meshes, materials, textures and their data.
///
/// All cross references are indices into the vectors of this struct, which
/// keeps the graph cheap to build and easy to walk in parallel.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Model {
    /// Nodes of the scene graph.
    pub nodes: Vec<Node>,
    /// Scenes (root sets).
    pub scenes: Vec<Scene>,
    /// Meshes.
    pub meshes: Vec<Mesh>,
    /// Materials.
    pub materials: Vec<Material>,
    /// Textures.
    pub textures: Vec<Texture>,
    /// Vertex / index / image data.
    pub accessors: Accessors,
    /// Units of the model, e.g. `millimeter`.
    pub unit: Option<String>,
    /// Up axis of the source coordinate system, e.g. `+Z`.
    pub up_axis: Option<String>,
    /// Global bounds.
    pub bounds: Option<Aabb>,
    /// Source file identifier.
    pub source: Option<String>,
    /// Producer metadata (JT version, originator, ...).
    pub extras: Option<serde_json::Value>,
}

impl Model {
    /// An empty model with a single default scene.
    pub fn new() -> Self {
        Self {
            scenes: vec![Scene::default()],
            ..Self::default()
        }
    }

    /// The default scene, creating one if the model has none.
    pub fn default_scene_mut(&mut self) -> &mut Scene {
        if self.scenes.is_empty() {
            self.scenes.push(Scene::default());
        }
        &mut self.scenes[0]
    }

    /// Append another model without changing its coordinates or transforms.
    ///
    /// Node, mesh, material, texture, buffer, and attribute references in
    /// `other` are rebased into this model before its data is appended. The
    /// incoming scenes remain separate scenes in the combined model.
    pub fn append(&mut self, mut other: Model) {
        let node_base = self.nodes.len();
        let mesh_base = self.meshes.len();
        let material_base = self.materials.len();
        let texture_base = self.textures.len();
        let buffer_base = self.accessors.buffers.len();
        let attribute_base = self.accessors.attributes.len();

        for node in &mut other.nodes {
            for child in &mut node.children {
                *child += node_base;
            }
            for instance in &mut node.instances {
                instance.mesh += mesh_base;
                if let Some(material) = &mut instance.material {
                    *material += material_base;
                }
            }
        }

        for mesh in &mut other.meshes {
            for primitive in &mut mesh.primitives {
                for attribute in &mut primitive.attributes {
                    *attribute += attribute_base;
                }
                if let Some(index) = &mut primitive.indices {
                    *index += attribute_base;
                }
                if let Some(material) = &mut primitive.material {
                    *material += material_base;
                }
            }
        }

        for attribute in &mut other.accessors.attributes {
            attribute.buffer += buffer_base;
        }

        for texture in &mut other.textures {
            texture.buffer += buffer_base;
        }

        for material in &mut other.materials {
            if let Some(texture) = &mut material.base_color.texture {
                *texture += texture_base;
            }
            if let Some(texture) = &mut material.metallic.texture {
                *texture += texture_base;
            }
            if let Some(texture) = &mut material.roughness.texture {
                *texture += texture_base;
            }
            if let Some(texture) = &mut material.emissive.texture {
                *texture += texture_base;
            }
            if let Some(texture) = &mut material.occlusion {
                *texture += texture_base;
            }
            if let Some(texture) = &mut material.normal {
                *texture += texture_base;
            }
            if let Some(texture) = &mut material.emissive_texture {
                *texture += texture_base;
            }
        }

        for scene in &mut other.scenes {
            for root in &mut scene.roots {
                *root += node_base;
            }
        }

        self.bounds = match (self.bounds, other.bounds) {
            (Some(a), Some(b)) => Some(a.union(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };

        self.nodes.append(&mut other.nodes);
        self.scenes.append(&mut other.scenes);
        self.meshes.append(&mut other.meshes);
        self.materials.append(&mut other.materials);
        self.textures.append(&mut other.textures);
        self.accessors.buffers.append(&mut other.accessors.buffers);
        self.accessors
            .attributes
            .append(&mut other.accessors.attributes);

        if self.source.is_none() {
            self.source = other.source;
        }
        if self.unit.is_none() {
            self.unit = other.unit;
        }
        if self.up_axis.is_none() {
            self.up_axis = other.up_axis;
        }
    }

    /// Append a node and return its index.
    pub fn push_node(&mut self, node: Node) -> usize {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    /// Append a mesh and return its index.
    pub fn push_mesh(&mut self, mesh: Mesh) -> usize {
        self.meshes.push(mesh);
        self.meshes.len() - 1
    }

    /// Append a material and return its index.
    pub fn push_material(&mut self, material: Material) -> usize {
        self.materials.push(material);
        self.materials.len() - 1
    }

    /// Return the index of `material`, appending it unless an identical
    /// material is already in the model.
    ///
    /// A source format repeats one appearance across many shapes; keeping a
    /// single entry per distinct material is what a glTF consumer expects.
    pub fn add_material(&mut self, material: Material) -> usize {
        if let Some(index) = self
            .materials
            .iter()
            .position(|existing| *existing == material)
        {
            return index;
        }
        self.push_material(material)
    }

    /// Nodes that stand for a part stored in another file and have nothing
    /// below them yet, as `(node index, file name as the assembly stores it)`.
    ///
    /// A JT assembly refers to each part file by name through a partition node;
    /// the reader keeps that name in [`EXTERNAL_FILE_KEY`] of the node's extras.
    /// Once [`Model::link_external`] has hung the part under the node it no
    /// longer appears here, so a caller can loop until the list is empty.
    pub fn external_references(&self) -> Vec<(usize, String)> {
        self.nodes
            .iter()
            .enumerate()
            .filter(|(_, node)| node.children.is_empty())
            .filter_map(|(index, node)| {
                let name = node.extras.as_ref()?.get(EXTERNAL_FILE_KEY)?.as_str()?;
                Some((index, name.to_owned()))
            })
            .collect()
    }

    /// Add `other` to this model as the content of a referenced file and return
    /// the indices of its root nodes.
    ///
    /// Unlike [`Model::append`] the incoming scenes are dropped: the roots are
    /// meant to hang below an assembly node through [`Model::link_external`], and
    /// a scene entry would draw them a second time at the origin. Call it once
    /// per file, then link the roots under every node that refers to the file.
    pub fn import_external(&mut self, other: Model) -> Vec<usize> {
        let node_base = self.nodes.len();
        let scene_count = self.scenes.len();
        let roots: Vec<usize> = other
            .scenes
            .iter()
            .flat_map(|scene| scene.roots.iter().map(move |root| root + node_base))
            .collect();
        self.append(other);
        self.scenes.truncate(scene_count);
        roots
    }

    /// Hang `roots` (from [`Model::import_external`]) below `node`.
    ///
    /// The roots keep their own transforms, so a part is placed by the node it
    /// is linked under. Linking the same roots below several nodes shares the
    /// subtree instead of copying it.
    pub fn link_external(&mut self, node: usize, roots: &[usize]) {
        if let Some(target) = self.nodes.get_mut(node) {
            target.children.extend_from_slice(roots);
        }
    }

    /// Total number of triangles across all meshes, when index counts are known.
    pub fn triangle_count(&self) -> usize {
        self.meshes
            .iter()
            .flat_map(|mesh| mesh.primitives.iter())
            .map(|primitive| {
                let count = self.primitive_vertex_count(primitive);
                match primitive.topology {
                    Topology::TriangleList | Topology::TriangleFan => count / 3,
                    Topology::TriangleStrip => count.saturating_sub(2),
                    _ => 0,
                }
            })
            .sum()
    }

    /// Total number of vertices across all primitives.
    pub fn vertex_count(&self) -> usize {
        self.meshes
            .iter()
            .flat_map(|mesh| mesh.primitives.iter())
            .map(|primitive| self.primitive_vertex_count(primitive))
            .sum()
    }

    /// Vertex count of a primitive, taken from its index buffer or POSITION.
    fn primitive_vertex_count(&self, primitive: &Primitive) -> usize {
        if let Some(indices) = primitive.indices {
            if let Some(attribute) = self.accessors.attribute(indices) {
                return attribute.count;
            }
        }
        primitive
            .attributes
            .iter()
            .filter_map(|index| self.accessors.attribute(*index))
            .find(|attribute| attribute.name == "POSITION")
            .map(|attribute| attribute.count)
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_transform_round_trips() {
        assert!(Transform::IDENTITY.is_identity());
        assert!(!Transform::translated([1.0, 0.0, 0.0]).is_identity());
    }

    #[test]
    fn new_model_has_default_scene() {
        let mut model = Model::new();
        let root = model.push_node(Node::named("root"));
        model.default_scene_mut().roots.push(root);
        assert_eq!(model.nodes.len(), 1);
        assert_eq!(model.scenes[0].roots, vec![root]);
    }

    /// A part file is loaded once and linked under every node that names it.
    #[test]
    fn an_external_part_is_linked_under_its_placeholder() {
        // An assembly: a root with two placeholders that name the same part file.
        let mut assembly = Model::new();
        let placeholder = |name: &str| Node {
            kind: Some("Partition".to_owned()),
            extras: Some(serde_json::json!({ EXTERNAL_FILE_KEY: name })),
            ..Node::default()
        };
        let first = assembly.push_node(placeholder("screw.jt"));
        let second = assembly.push_node(placeholder("C:\\cad\\screw.jt"));
        let root = assembly.push_node(Node {
            children: vec![first, second],
            ..Node::default()
        });
        assembly.default_scene_mut().roots.push(root);

        let unresolved = assembly.external_references();
        assert_eq!(
            unresolved,
            vec![
                (first, "screw.jt".to_owned()),
                (second, "C:\\cad\\screw.jt".to_owned())
            ]
        );

        // The part file: one root node with one child.
        let mut part = Model::new();
        let leaf = part.push_node(Node::default());
        let part_root = part.push_node(Node {
            children: vec![leaf],
            ..Node::default()
        });
        part.default_scene_mut().roots.push(part_root);

        let scenes = assembly.scenes.len();
        let nodes = assembly.nodes.len();
        let roots = assembly.import_external(part);

        // The part is stored once, its roots are rebased, and no scene is added.
        assert_eq!(roots, vec![nodes + part_root]);
        assert_eq!(assembly.nodes.len(), nodes + 2);
        assert_eq!(assembly.scenes.len(), scenes);

        assembly.link_external(first, &roots);
        assert_eq!(assembly.external_references().len(), 1);
        assembly.link_external(second, &roots);
        assert!(assembly.external_references().is_empty());
        assert_eq!(
            assembly.nodes[first].children,
            assembly.nodes[second].children
        );
    }
}
