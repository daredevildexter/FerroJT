    /// Append another scene model while keeping its transforms and coordinates unchanged.
    ///
    /// Every cross-reference is rebased for the vectors in the combined model,
    /// while node transforms, mesh positions and accessors remain untouched.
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
        self.accessors
            .buffers
            .append(&mut other.accessors.buffers);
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
