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
    /// incoming scene roots remain separate roots in the combined model.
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

    #[test]
    fn append_rebases_graph_references_without_changing_transforms() {
        let mut base = Model::new();
        base.push_node(Node::named("existing"));
        base.push_mesh(Mesh::default());
        base.push_material(Material::default());
        base.accessors.push_buffer(vec![1]);
        base.accessors.push_attribute(super::super::Attribute {
            name: "EXISTING".into(),
            buffer: 0,
            offset: 0,
            count: 1,
            components: 1,
            component_type: super::super::ComponentType::U8,
            normalized: false,
            min: None,
            max: None,
        });

        let mut incoming = Model::new();
        let child = incoming.push_node(Node {
            name: Some("child".into()),
            transform: Transform::translated([12.0, -3.0, 8.0]),
            instances: vec![Instance {
                mesh: 0,
                material: Some(0),
                lod_bias: 1.0,
            }],
            ..Node::default()
        });
        let mut root = Node::named("incoming");
        root.children.push(child);
        let root = incoming.push_node(root);
        incoming.scenes[0].roots.push(root);
        incoming.push_mesh(Mesh {
            primitives: vec![Primitive {
                attributes: vec![0],
                indices: Some(0),
                material: Some(0),
                ..Primitive::default()
            }],
            ..Mesh::default()
        });
        incoming.push_material(Material::default());
        incoming.accessors.push_buffer(vec![2]);
        incoming.accessors.push_attribute(super::super::Attribute {
            name: "POSITION".into(),
            buffer: 0,
            offset: 0,
            count: 1,
            components: 1,
            component_type: super::super::ComponentType::U8,
            normalized: false,
            min: None,
            max: None,
        });

        base.append(incoming);

        assert_eq!(base.scenes[0].roots, vec![]);
        assert_eq!(base.scenes[1].roots, vec![2]);
        assert_eq!(base.nodes[2].children, vec![1]);
        assert_eq!(base.nodes[1].transform.translation, [12.0, -3.0, 8.0]);
        assert_eq!(base.nodes[1].instances[0].mesh, 1);
        assert_eq!(base.nodes[1].instances[0].material, Some(1));
        assert_eq!(base.meshes[1].primitives[0].attributes, vec![1]);
        assert_eq!(base.meshes[1].primitives[0].indices, Some(1));
        assert_eq!(base.meshes[1].primitives[0].material, Some(1));
        assert_eq!(base.accessors.attributes[1].buffer, 1);
    }
}
