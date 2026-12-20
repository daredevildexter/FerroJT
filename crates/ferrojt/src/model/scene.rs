//! Scene hierarchy: model, scenes, nodes, transforms and instances.

use std::collections::{HashMap, HashSet};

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

    /// Copy one node and everything below it into a model of its own.
    ///
    /// The result holds only what the subtree uses: the meshes its instances
    /// point at, the materials and textures those need, and just the attribute
    /// and buffer data behind them, so exporting it writes one part and not the
    /// whole assembly it came from. Every index is rebased. The new model has a
    /// single scene whose only root is the copy of `root`, and it keeps the
    /// unit and the up axis of this model.
    ///
    /// The node keeps its own transform but none of its ancestors', so a part
    /// comes out in its own coordinates, not at its place in the assembly.
    ///
    /// A model read with every level of detail holds each part once per tier.
    /// With `finest_lod_only` a `RangeLOD` or `LOD` node keeps only its first
    /// child that holds geometry, which is the finest tier, the same rule
    /// [`JtFile::to_model`](crate::jt::JtFile::to_model) applies.
    ///
    /// Returns `None` when `root` is not a node of this model.
    pub fn extract_subtree(&self, root: usize, finest_lod_only: bool) -> Option<Model> {
        if root >= self.nodes.len() {
            return None;
        }

        // The nodes to keep, parents before children, in the order of the walk.
        let mut nodes = Remap::default();
        let mut stack = vec![root];
        while let Some(index) = stack.pop() {
            if nodes.contains(index) {
                continue;
            }
            nodes.add(index);
            let children = self.kept_children(index, finest_lod_only);
            stack.extend(children.into_iter().rev());
        }

        // Everything those nodes reach, numbered in the order it is met.
        let mut meshes = Remap::default();
        let mut materials = Remap::default();
        for &index in &nodes.order {
            for instance in &self.nodes[index].instances {
                if instance.mesh < self.meshes.len() {
                    meshes.add(instance.mesh);
                    if let Some(material) = instance.material.filter(|m| *m < self.materials.len())
                    {
                        materials.add(material);
                    }
                }
            }
        }
        let mut attributes = Remap::default();
        for &index in &meshes.order {
            for primitive in &self.meshes[index].primitives {
                let used = primitive
                    .attributes
                    .iter()
                    .copied()
                    .chain(primitive.indices);
                for attribute in used.filter(|a| *a < self.accessors.attributes.len()) {
                    attributes.add(attribute);
                }
                if let Some(material) = primitive.material.filter(|m| *m < self.materials.len()) {
                    materials.add(material);
                }
            }
        }
        let mut textures = Remap::default();
        for &index in &materials.order {
            let material = &self.materials[index];
            let used = [
                material.base_color.texture,
                material.metallic.texture,
                material.roughness.texture,
                material.emissive.texture,
                material.occlusion,
                material.normal,
                material.emissive_texture,
            ];
            for texture in used.into_iter().flatten() {
                if texture < self.textures.len() {
                    textures.add(texture);
                }
            }
        }
        let mut buffers = Remap::default();
        for &index in &attributes.order {
            let buffer = self.accessors.attributes[index].buffer;
            if buffer < self.accessors.buffers.len() {
                buffers.add(buffer);
            }
        }
        for &index in &textures.order {
            let buffer = self.textures[index].buffer;
            if buffer < self.accessors.buffers.len() {
                buffers.add(buffer);
            }
        }

        // Copy it all across with the new numbers.
        let mut out = Model::new();
        out.unit = self.unit.clone();
        out.up_axis = self.up_axis.clone();
        out.extras = self.extras.clone();
        out.source = self.nodes[root]
            .name
            .clone()
            .or_else(|| self.source.clone());

        for &index in &nodes.order {
            let mut node = self.nodes[index].clone();
            node.children = self
                .kept_children(index, finest_lod_only)
                .into_iter()
                .filter_map(|child| nodes.get(child))
                .collect();
            node.instances = node
                .instances
                .into_iter()
                .filter_map(|mut instance| {
                    instance.mesh = meshes.get(instance.mesh)?;
                    instance.material = instance.material.and_then(|m| materials.get(m));
                    Some(instance)
                })
                .collect();
            out.nodes.push(node);
        }
        for &index in &meshes.order {
            let mut mesh = self.meshes[index].clone();
            for primitive in &mut mesh.primitives {
                primitive.attributes = primitive
                    .attributes
                    .iter()
                    .filter_map(|a| attributes.get(*a))
                    .collect();
                primitive.indices = primitive.indices.and_then(|i| attributes.get(i));
                primitive.material = primitive.material.and_then(|m| materials.get(m));
            }
            out.meshes.push(mesh);
        }
        for &index in &materials.order {
            let mut material = self.materials[index].clone();
            let texture = |slot: &mut Option<usize>| *slot = slot.and_then(|t| textures.get(t));
            texture(&mut material.base_color.texture);
            texture(&mut material.metallic.texture);
            texture(&mut material.roughness.texture);
            texture(&mut material.emissive.texture);
            texture(&mut material.occlusion);
            texture(&mut material.normal);
            texture(&mut material.emissive_texture);
            out.materials.push(material);
        }
        for &index in &textures.order {
            let mut texture = self.textures[index].clone();
            texture.buffer = buffers.get(texture.buffer).unwrap_or_default();
            out.textures.push(texture);
        }
        for &index in &attributes.order {
            let mut attribute = self.accessors.attributes[index].clone();
            attribute.buffer = buffers.get(attribute.buffer).unwrap_or_default();
            out.accessors.attributes.push(attribute);
        }
        for &index in &buffers.order {
            out.accessors
                .buffers
                .push(self.accessors.buffers[index].clone());
        }

        out.scenes[0].name = out.source.clone();
        out.scenes[0].roots.push(0);
        Some(out)
    }

    /// The children of `index` that [`Model::extract_subtree`] follows.
    fn kept_children(&self, index: usize, finest_lod_only: bool) -> Vec<usize> {
        let node = &self.nodes[index];
        let children = node
            .children
            .iter()
            .copied()
            .filter(|c| *c < self.nodes.len());
        let is_span = matches!(node.kind.as_deref(), Some("RangeLOD" | "LOD"));
        if finest_lod_only && is_span {
            let all: Vec<usize> = children.collect();
            let finest = all
                .iter()
                .copied()
                .find(|child| self.holds_geometry(*child, &mut HashSet::new()));
            return finest.map_or(all, |child| vec![child]);
        }
        children.collect()
    }

    /// `true` when `index` or anything below it carries a mesh instance.
    fn holds_geometry(&self, index: usize, seen: &mut HashSet<usize>) -> bool {
        if !seen.insert(index) {
            return false;
        }
        let Some(node) = self.nodes.get(index) else {
            return false;
        };
        !node.instances.is_empty()
            || node
                .children
                .iter()
                .any(|child| self.holds_geometry(*child, seen))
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

/// Old index to new index, numbered in the order the old ones were first met.
#[derive(Default)]
struct Remap {
    map: HashMap<usize, usize>,
    order: Vec<usize>,
}

impl Remap {
    fn add(&mut self, old: usize) -> usize {
        if let Some(new) = self.map.get(&old) {
            return *new;
        }
        let new = self.order.len();
        self.map.insert(old, new);
        self.order.push(old);
        new
    }

    fn contains(&self, old: usize) -> bool {
        self.map.contains_key(&old)
    }

    fn get(&self, old: usize) -> Option<usize> {
        self.map.get(&old).copied()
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

    /// One part is copied out of an assembly with only the data it uses.
    #[test]
    fn a_part_is_extracted_with_only_its_own_data() {
        use crate::model::{Attribute, BufferBlock, ComponentType};

        let mut model = Model::new();
        // Three buffers, one per mesh, and one position attribute on each.
        let mut mesh_of = Vec::new();
        for tag in 0..3u8 {
            let buffer = model.accessors.buffers.len();
            model
                .accessors
                .buffers
                .push(BufferBlock::new(vec![tag; 12]));
            let attribute = model.accessors.attributes.len();
            model.accessors.attributes.push(Attribute {
                name: "POSITION".to_owned(),
                buffer,
                offset: 0,
                count: 1,
                components: 3,
                component_type: ComponentType::F32,
                normalized: false,
                min: None,
                max: None,
            });
            mesh_of.push(model.push_mesh(Mesh {
                primitives: vec![Primitive {
                    attributes: vec![attribute],
                    ..Primitive::default()
                }],
                ..Mesh::default()
            }));
        }
        let shape = |mesh: usize| Node {
            kind: Some("Shape".to_owned()),
            instances: vec![Instance {
                mesh,
                material: None,
                lod_bias: 0.0,
            }],
            ..Node::default()
        };
        // Part A: a range LOD with a fine and a coarse tier. Part B: one shape.
        let fine = model.push_node(shape(mesh_of[0]));
        let coarse = model.push_node(shape(mesh_of[1]));
        let span = model.push_node(Node {
            kind: Some("RangeLOD".to_owned()),
            children: vec![fine, coarse],
            ..Node::default()
        });
        let part_a = model.push_node(Node {
            kind: Some("Part".to_owned()),
            name: Some("A".to_owned()),
            children: vec![span],
            ..Node::default()
        });
        let other = model.push_node(shape(mesh_of[2]));
        let part_b = model.push_node(Node {
            kind: Some("Part".to_owned()),
            children: vec![other],
            ..Node::default()
        });
        let root = model.push_node(Node {
            children: vec![part_a, part_b],
            ..Node::default()
        });
        model.default_scene_mut().roots.push(root);

        // Every tier, as the viewer holds them: both meshes of part A come along.
        let all = model.extract_subtree(part_a, false).expect("a node");
        assert_eq!((all.nodes.len(), all.meshes.len()), (4, 2));

        // The finest tier only: one shape, one mesh, one attribute, one buffer.
        let one = model.extract_subtree(part_a, true).expect("a node");
        assert_eq!(one.nodes.len(), 3);
        assert_eq!(one.meshes.len(), 1);
        assert_eq!(one.accessors.attributes.len(), 1);
        assert_eq!(one.accessors.buffers.len(), 1);
        assert_eq!(one.accessors.buffers[0].bytes, vec![0u8; 12]);
        assert_eq!(one.scenes.len(), 1);
        assert_eq!(one.scenes[0].roots, vec![0]);
        assert_eq!(one.source.as_deref(), Some("A"));
        let shape = one
            .nodes
            .iter()
            .find(|n| !n.instances.is_empty())
            .expect("the shape");
        assert_eq!(shape.instances[0].mesh, 0);
        assert_eq!(one.meshes[0].primitives[0].attributes, vec![0]);

        // Part B lands on the data of mesh 2, renumbered to 0.
        let b = model.extract_subtree(part_b, true).expect("a node");
        assert_eq!(b.accessors.buffers[0].bytes, vec![2u8; 12]);

        assert!(model.extract_subtree(model.nodes.len(), true).is_none());
    }
}
