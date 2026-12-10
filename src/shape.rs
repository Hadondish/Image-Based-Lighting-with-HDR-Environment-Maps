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
}

pub trait Shape {
    fn transform(&self) -> &Transform;
    fn material(&self) -> &Material;

    // intersect ray that has been moved in to space
    fn local_intersect(&self, local_ray: &Ray, t_min: f64, t_max: f64) -> Option<(f64, Vec3)>;

    // Texture color at a hit point (in object space).
    // Shapes without a texture keep this default (None) and use their own color.
    fn texture_color(&self, _local_point: Vec3) -> Option<Color> {
        None
    }

    fn hit(&self, ray: &Ray, t_min: f64, t_max: f64) -> Option<Hit> {
        let local_ray = self.transform().ray_to_object(ray);
        let (t, local_normal) = self.local_intersect(&local_ray, t_min, t_max)?;

        let point = ray.at(t);

        let mut normal = self.transform().normal_to_world(local_normal);

        if normal.dot(ray.direction()) > 0.0 {
            normal = normal * -1.0;
        }

        // Texture mapping: the picture's color becomes the diffuse color.
        let mut material = *self.material();
        if let Some(tex_color) = self.texture_color(local_ray.at(t)) {
            material.diffuse = material.diffuse * tex_color;
        }

        Some(Hit {
            t,
            point,
            normal,
            material,
        })
    }
}