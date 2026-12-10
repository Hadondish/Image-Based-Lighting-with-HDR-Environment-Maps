use crate::material::Material;
use crate::ray::Ray;
use crate::transform::Transform;
use crate::vec3::{Color, Vec3};

#[derive(Debug, Clone, Copy)]

pub struct Hit {
    // Distance along the ray
    pub t: f64,
    pub point: Vec3,
    pub normal: Vec3,
    pub material: Material,
    // Final project: true if the ray hit the OUTSIDE of the surface.
    // Glass needs this to know if the ray is going into the glass or coming out.
    pub front_face: bool,
}

// Send + Sync: shapes can be shared by the threads that render rows in
// parallel (rayon, step 5). All our shapes are plain data, so this is free.
pub trait Shape: Send + Sync {
    fn transform(&self) -> &Transform;
    fn material(&self) -> &Material;

    // intersect ray that has been moved in to space
    fn local_intersect(&self, local_ray: &Ray, t_min: f64, t_max: f64) -> Option<(f64, Vec3)>;

    // Texture color at a hit point (in object space).
    // Shapes without a texture keep this default (None) and use their own color.
    fn texture_color(&self, _local_point: Vec3) -> Option<Color> {
        None
    }

    // Final project: like local_intersect, but also says WHICH part was hit
    // (for a mesh: the triangle), so a shape made of parts can give each part
    // its own material (the car: paint, glass, tires, chrome in one mesh).
    fn local_intersect_part(&self, local_ray: &Ray, t_min: f64, t_max: f64) -> Option<(f64, Vec3, usize)> {
        self.local_intersect(local_ray, t_min, t_max).map(|(t, n)| (t, n, 0))
    }

    // The material of one part. Most shapes have just one material.
    fn part_material(&self, _part: usize) -> Material {
        *self.material()
    }

    fn hit(&self, ray: &Ray, t_min: f64, t_max: f64) -> Option<Hit> {
        let local_ray = self.transform().ray_to_object(ray);
        let (t, local_normal, part) = self.local_intersect_part(&local_ray, t_min, t_max)?;

        let point = ray.at(t);

        let mut normal = self.transform().normal_to_world(local_normal);

        // Make the normal face the ray, and remember which side we were on.
        let front_face = normal.dot(ray.direction()) < 0.0;
        if !front_face {
            normal = normal * -1.0;
        }

        // Texture mapping: the picture's color becomes the diffuse color.
        let mut material = self.part_material(part);
        if let Some(tex_color) = self.texture_color(local_ray.at(t)) {
            material.diffuse = material.diffuse * tex_color;
        }

        Some(Hit {
            t,
            point,
            normal,
            material,
            front_face,
        })
    }
}