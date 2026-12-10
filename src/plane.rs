use crate::material::Material;
use crate::ray::Ray;
use crate::shape::Shape;
use crate::transform::Transform;
use crate::vec3::Vec3;


const PARALLEL_EPS: f64 = 1e-12;

#[derive(Debug, Clone, Copy)]
pub struct Plane {
    pub transform: Transform,
    pub material: Material,
}

impl Plane {
    // New plane
    pub fn new(transform: Transform, material: Material) -> Self {
        Self {
            transform,
            material,
        }
    }

    pub fn ground(y: f64, material: Material) -> Self {
        Self::new(
            Transform:: new (
                Vec3::new(0.0, y, 0.0),
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 1.0, 1.0),
            ),
            material,
        )
    }
}

impl Shape for Plane {
    fn transform(&self) -> &Transform {
        &self.transform
    }

    fn material(&self) -> &Material {
        &self.material
    }

    fn local_intersect(&self, ray: &Ray, t_min: f64, t_max: f64) -> Option<(f64, Vec3)> {
        let o = ray.origin();
        let d = ray.direction();
        if d.y.abs() < PARALLEL_EPS {
            // Paralle doesn't hit the plane
            return None; 
        }
        let t = -o.y / d.y;
        if t <= t_min || t >= t_max {
            return None;
        }

        Some((t, Vec3::new(0.0, 1.0, 0.0)))

    }
}

#[cfg(test)]

mod tests {
    use super::*;
    use crate::vec3::Color;
 
    const EPS: f64 = 1e-9;
 
    fn grey() -> Material {
        Material::lambert(Color::new(0.5, 0.5, 0.5))
    }
 
    fn close(a: Vec3, b: Vec3, eps: f64) -> bool {
        (a.x - b.x).abs() < eps && (a.y - b.y).abs() < eps && (a.z - b.z).abs() < eps
    }
 
    #[test]
    fn straight_down_onto_ground() {
        let p = Plane::ground(0.0, grey());
        let r = Ray::new(Vec3::new(2.0, 5.0, -3.0), Vec3::new(0.0, -1.0, 0.0));
        let hit = p.hit(&r, 1e-6, f64::INFINITY).unwrap();
        assert!((hit.t - 5.0).abs() < EPS);
        assert!(close(hit.point, Vec3::new(2.0, 0.0, -3.0), EPS));
        assert!(close(hit.normal, Vec3::new(0.0, 1.0, 0.0), EPS));
    }
}