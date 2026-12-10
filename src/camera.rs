use crate::ray::Ray;
use crate::vec3::Vec3;



pub struct Camera {
    pub eye: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub fov_degrees: f64,
    pub aspect: f64,

    pub u: Vec3,
    pub v: Vec3,
    pub w: Vec3,
    half_width: f64,
    half_height: f64,
    lower_left: Vec3,
    horizontal: Vec3,
    vertical: Vec3,
}

impl Camera {
    pub fn new(eye: Vec3, target:Vec3, up: Vec3, fov_degrees: f64, aspect: f64) -> Self {
        assert!(fov_degrees > 0.0 && fov_degrees < 180.0, "The Field of View has to be in (0, 180)");
        assert!(aspect > 0.0, "Aspect should be positive");

        //Camera Basis
        let w = (eye - target).normalize();
        let u = up.cross(w).normalize();
        let v = w.cross(u);

        // View plane with diancev 1 in front of eye
        let half_height = (fov_degrees.to_radians() / 2.0).tan();
        let half_width = aspect * half_height;

        let lower_left = eye - w -u * half_width - v * half_height;
        let horizontal = u * (2.0 * half_width);
        let vertical = v * (2.0 * half_height);

        Self {
            eye, target, up, fov_degrees, aspect, u, v, w, half_width, half_height, lower_left, horizontal, vertical
        }
    }



    // World View
    pub fn viewplane_point(&self, s: f64, t:f64) -> Vec3 {
        self.lower_left + self.horizontal * s + self.vertical * t
    }

    // Shoot ray from eye through the view plane at (s,t), where direction is unit length
    pub fn get_ray(&self, s: f64, t: f64) -> Ray {
        let dir = (self.viewplane_point(s,t) - self.eye).normalize();
        Ray::new(self.eye, dir)


    }

    pub fn half_width(&self) -> f64 {
        self.half_width
    }

    pub fn half_height(&self) -> f64 {
        self.half_height
    }

    
}


#[cfg(test)]
// Tests
mod tests {
    use super::*;

    const EPS: f64 = 1e-9;
    
    fn close(a: Vec3, b: Vec3, eps: f64) -> bool {
        (a.x - b.x).abs() < eps && (a.y - b.y).abs() < eps && (a.z - b.z).abs() < eps 
    }


    fn test_camera() -> Camera {
        Camera::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -1.0), Vec3::new(0.0, 1.0, 0.0), 90.0, 1.0)
    }

    #[test]
    fn basis_orthonormal_right_hand_test() {
        let cam = Camera::new(Vec3::new(3.0, 2.0, 5.0), Vec3::new(-1.0, 0.5, 0.0), Vec3::new(0.0, 1.0, 0.0), 60.0, 4.0 / 3.0);

        assert!((cam.u.length() - 1.0).abs() < EPS);
        assert!((cam.v.length() - 1.0).abs() < EPS);
        assert!((cam.w.length() - 1.0).abs() < EPS);

        assert!(cam.u.dot(cam.v).abs() < EPS);
        assert!(cam.u.dot(cam.w).abs() < EPS);
        assert!(cam.v.dot(cam.w).abs() < EPS);
        assert!(close(cam.u.cross(cam.v), cam.w, EPS));
    }

    #[test]
    fn basis_looking_down() {
        let cam = test_camera();
        assert!(close(cam.u, Vec3::new(1.0, 0.0, 0.0), EPS));
        assert!(close(cam.v, Vec3::new(0.0, 1.0, 0.0), EPS));
        assert!(close(cam.w, Vec3::new(0.0, 0.0, 1.0), EPS));
    }

    #[test]
    fn center_pointing_to_target() {
        let cam = Camera::new(Vec3:: new(3.0, 2.0, 5.0), Vec3:: new(-1.0, 0.5, 0.0), Vec3::new(0.0, 1.0, 0.0), 45.0, 16.0/ 9.0);
        let ray = cam.get_ray(0.5, 0.5);
        let expected = (cam.target - cam.eye).normalize();
        assert!(close(ray.origin(), cam.eye, EPS));
        assert!(close(ray.direction(), expected, EPS));

    }
    
    #[test]
    fn corner_point_aspect_fov() {
        let cam = Camera::new(Vec3::new(0.0, 0.0, 5.0), Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), 60.0, 2.0);

        let hh = (30f64).to_radians().tan();
        let hw = 2.0 * hh;
        assert!((cam.half_height() - hh).abs() < EPS);
        assert!((cam.half_width() - hw).abs() < EPS);

        assert!(close(cam.viewplane_point(0.0, 0.0), Vec3::new(-hw, -hh, 4.0), EPS));
        assert!(close(cam.viewplane_point(1.0, 0.0), Vec3::new(hw, -hh, 4.0), EPS));
        assert!(close(cam.viewplane_point(0.0, 1.0), Vec3::new(-hw, hh, 4.0), EPS));
        assert!(close(cam.viewplane_point(1.0, 1.0), Vec3::new(hw, hh, 4.0), EPS));

        let expected = Vec3::new(hw, hh, -1.0).normalize();
        assert!(close(cam.get_ray(1.0, 1.0).direction(), expected, EPS));
    }
}