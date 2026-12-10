use crate::ray::Ray;
use crate::vec3::Vec3;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform {
    pub translate: Vec3,
    pub rotate: Vec3,
    pub scale: Vec3,
}

impl Transform {
    pub fn new(translate: Vec3, rotate: Vec3, scale: Vec3) -> Self {
        assert!(
            scale.x != 0.0 && scale.y != 0.0 && scale.z != 0.0,
            "Scaler components have to be 0"
        );
        Self {
            translate,
            rotate,
            scale,
        }
    }
 
    pub fn identity() -> Self {
        Self::new(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 1.0),
        )
    }
 

 
    fn rotate_x(v: Vec3, deg: f64) -> Vec3 {
        let (s, c) = deg.to_radians().sin_cos();
        Vec3::new(v.x, v.y * c - v.z * s, v.y * s + v.z * c)
    }
 
    fn rotate_y(v: Vec3, deg: f64) -> Vec3 {
        let (s, c) = deg.to_radians().sin_cos();
        Vec3::new(v.x * c + v.z * s, v.y, -v.x * s + v.z * c)
    }
 
    fn rotate_z(v: Vec3, deg: f64) -> Vec3 {
        let (s, c) = deg.to_radians().sin_cos();
        Vec3::new(v.x * c - v.y * s, v.x * s + v.y * c, v.z)
    }
 
    // World view rotation
    fn rotate_forward(&self, v: Vec3) -> Vec3 {
        let r = self.rotate;
        Self::rotate_z(Self::rotate_y(Self::rotate_x(v, r.x), r.y), r.z)
    }
 
    //Inverse of rotation
    fn rotate_inverse(&self, v: Vec3) -> Vec3 {
        let r = self.rotate;
        Self::rotate_x(Self::rotate_y(Self::rotate_z(v, -r.z), -r.y), -r.x)
    }
 
    fn divide_by_scale(&self, v: Vec3) -> Vec3 {
        Vec3::new(v.x / self.scale.x, v.y / self.scale.y, v.z / self.scale.z)
    }
 
    
    pub fn point_to_world(&self, p: Vec3) -> Vec3 {
        self.translate + self.rotate_forward(p * self.scale)
    }
 
    pub fn point_to_object(&self, p: Vec3) -> Vec3 {
        self.divide_by_scale(self.rotate_inverse(p - self.translate))
    }
 
    // Direction for translation
    pub fn vector_to_object(&self, v: Vec3) -> Vec3 {
        self.divide_by_scale(self.rotate_inverse(v))
    }
 
    // Inverse transpose,  normalize
    pub fn normal_to_world(&self, n: Vec3) -> Vec3 {
        self.rotate_forward(self.divide_by_scale(n)).normalize()
    }
 
    // World ray into object space
    pub fn ray_to_object(&self, ray: &Ray) -> Ray {
        Ray::new(
            self.point_to_object(ray.origin()),
            self.vector_to_object(ray.direction()),
        )
    }
}


#[cfg(test)]
mod tests {
    use super::*;
 
    const EPS: f64 = 1e-9;
 
    fn close(a: Vec3, b: Vec3, eps: f64) -> bool {
        (a.x - b.x).abs() < eps && (a.y - b.y).abs() < eps && (a.z - b.z).abs() < eps
    }
 
    fn change() -> Transform {
        Transform::new(
            Vec3::new(1.0, -2.0, 3.0),
            Vec3::new(30.0, 45.0, -60.0),
            Vec3::new(2.0, 0.5, 3.0),
        )
    }
 
    #[test]
    fn identity_test() {
        let t = Transform::identity();
        let p = Vec3::new(1.5, -2.0, 7.0);
        assert!(close(t.point_to_world(p), p, EPS));
        assert!(close(t.point_to_object(p), p, EPS));
    }
}