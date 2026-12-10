use crate::material::Material;
use crate::ray::Ray;
use crate::shape::Shape;
use crate::texture::{sphere_uv, Texture};
use crate::transform::Transform;
use crate::vec3::{Color, Vec3};

#[derive(Debug, Clone)]
pub struct Sphere {
    pub transform: Transform,
    pub material: Material,
    //  picture wrapped around the sphere (spherical u, v).
    pub texture: Option<Texture>,
}

impl Sphere {
    // Sphere with the given center and radius.
    pub fn new(center: Vec3, radius: f64, material: Material) -> Self {
        assert!(radius > 0.0, "Sphere radius must be positive");
        Self {
            transform: Transform::new(
                center,
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(radius, radius, radius),
            ),
            material,
            texture: None,
        }
    }

    // Wrap the picture around the sphere.
    pub fn with_texture(mut self, texture: Texture) -> Self {
        self.texture = Some(texture);
        self
    }

    // Spin / tilt the sphere (degrees about X, Y, Z). Keeps center and radius.
    pub fn with_rotation(mut self, rotate: Vec3) -> Self {
        self.transform = Transform::new(self.transform.translate, rotate, self.transform.scale);
        self
    }
}

impl Shape for Sphere {
    fn transform(&self) -> &Transform {
        &self.transform
    }

    fn material(&self) -> &Material {
        &self.material
    }

    fn local_intersect(&self, ray: &Ray, t_min: f64, t_max: f64) -> Option<(f64, Vec3)> {
        let o = ray.origin();
        let d = ray.direction();
        let a = d.dot(d);
        let h = d.dot(o);
        let c = o.dot(o) - 1.0;

        let disc = h * h - a * c;
        if disc < 0.0 {
            return None;
        }
        let sqrt_d = disc.sqrt();

        // Closer root first, then goes to the farther one
        let mut t = (-h - sqrt_d) / a;
        if t <= t_min || t >= t_max {
            t = (-h + sqrt_d) / a;
            if t <= t_min || t >= t_max {
                return None;
            }
        }

        // normal is hit point
        Some((t, ray.at(t)))
    }

    // Texture mapping: the hit point in object space is on the unit sphere,
    // so spherical coordinates give (u, v) directly.
    fn texture_color(&self, local_point: Vec3) -> Option<Color> {
        let texture = self.texture.as_ref()?; // no texture -> None -> normal color
        let (u, v) = sphere_uv(local_point);
        Some(texture.sample(u, v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f64 = 1e-9;

    fn red() -> Material {
        Material::lambert(Color::new(1.0, 0.0, 0.0))
    }

    fn close(a: Vec3, b: Vec3, eps: f64) -> bool {
        (a.x - b.x).abs() < eps && (a.y - b.y).abs() < eps && (a.z - b.z).abs() < eps
    }

    #[test]
    fn head_on_hit() {
        // Unit sphere,  z = -5; near surface at z = -4 thus t = 4.
        let s = Sphere::new(Vec3::new(0.0, 0.0, -5.0), 1.0, red());
        let r = Ray::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -1.0));
        let hit = s.hit(&r, 1e-6, f64::INFINITY).unwrap();
        assert!((hit.t - 4.0).abs() < EPS);
        assert!(close(hit.point, Vec3::new(0.0, 0.0, -4.0), EPS));
        assert!(close(hit.normal, Vec3::new(0.0, 0.0, 1.0), EPS));
        assert_eq!(hit.material, red());
    }

    #[test]
    fn radius_comes_from_scale() {
        // Radius 2 at z = -10: near surface at z = -8 thus t = 8
        let s = Sphere::new(Vec3::new(0.0, 0.0, -10.0), 2.0, red());
        let r = Ray::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -1.0));
        let hit = s.hit(&r, 1e-6, f64::INFINITY).unwrap();
        assert!((hit.t - 8.0).abs() < EPS);
    }

    #[test]
    fn miss_returns_none() {
        let s = Sphere::new(Vec3::new(0.0, 0.0, -5.0), 1.0, red());
        let beside = Ray::new(Vec3::new(1.5, 0.0, 0.0), Vec3::new(0.0, 0.0, -1.0));
        assert!(s.hit(&beside, 1e-6, f64::INFINITY).is_none());
    }

    #[test]
    fn off_center_hit_known_answer() {
        // Unit sphere at origin, ray at y = 0.6 along X axis: hits (-0.8, 0.6, 0), t = 4.2.
        let s = Sphere::new(Vec3::new(0.0, 0.0, 0.0), 1.0, red());
        let r = Ray::new(Vec3::new(-5.0, 0.6, 0.0), Vec3::new(1.0, 0.0, 0.0));
        let hit = s.hit(&r, 1e-6, f64::INFINITY).unwrap();
        assert!((hit.t - 4.2).abs() < EPS);
        assert!(close(hit.point, Vec3::new(-0.8, 0.6, 0.0), EPS));
        assert!(close(hit.normal, Vec3::new(-0.8, 0.6, 0.0), EPS));
    }

    #[test]
    fn textured_sphere_uses_picture_color() {
        // 2x1 picture: left half red, right half blue. White material.
        let blue = Color::new(0.0, 0.0, 1.0);
        let tex = Texture::from_pixels(2, 1, vec![Color::new(1.0, 0.0, 0.0), blue]);
        let s = Sphere::new(Vec3::new(0.0, 0.0, 0.0), 1.0, Material::lambert(Color::new(1.0, 1.0, 1.0)))
            .with_texture(tex);
        // Seen from +Z, right of center is u > 0.5 -> right half of the picture (blue).
        let r = Ray::new(Vec3::new(0.3, 0.0, 5.0), Vec3::new(0.0, 0.0, -1.0));
        assert_eq!(s.hit(&r, 1e-6, f64::INFINITY).unwrap().material.diffuse, blue);
        // Left of center -> red.
        let r = Ray::new(Vec3::new(-0.3, 0.0, 5.0), Vec3::new(0.0, 0.0, -1.0));
        assert_eq!(s.hit(&r, 1e-6, f64::INFINITY).unwrap().material.diffuse, red().diffuse);
    }
}