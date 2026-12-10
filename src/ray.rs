// So a ray is P(t) = Origin + t *Direction

/*
Kevin Tran
September 6, 2026
CS 116A
Ray

*/

// Imports
use std:: fmt;
use crate:: vec3::Vec3;
use crate:: mat4:: Mat4;

// Ray Structures
pub struct Ray {
    origin: Vec3,
    direction: Vec3,
}


impl Ray {
    pub fn new(origin: Vec3, direction: Vec3) -> Self {
        Ray { origin, direction }
    }

    // Create the Accessors for both the ray's origin and direction
    pub fn origin( &self) -> Vec3 {
        self.origin
    }

    pub fn direction(&self) -> Vec3 {
        self.direction 
    }


    pub fn at(&self, t:f64) -> Vec3 {
        self.origin + self.direction * t
    }

    // Transform this ray by a 4 by 4 matrix
    pub fn transform(&self, mat: &Mat4) -> Ray {
        Ray::new(
            mat.transform_point(self.origin),
            mat.transform_vector(self.direction),
        )
    }
}


impl fmt::Display for Ray {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write! (
            f,
            "Ray Status - Origin: {}, Direction: {}",
            self.origin, self.direction
        )
    }
}

// 5 Tests for Test Suite
mod tests {
    use super:: *;

    #[test]
    fn test_accessors() {
        let origin = Vec3:: new(2.0, 3.0, 4.0);
        let direction = Vec3::new(0.0, 0.0, 2.0);
        let r = Ray::new(origin, direction);

        assert_eq!(r.origin(), origin);
        assert_eq!(r.direction(), direction);

    }


    // Test for Positive
    #[test]
    fn test_at_positive() {
        let r = Ray::new(Vec3::new(0.0, 0.0, 0.0), Vec3:: new(1.0, 2.0, 3.0));
        let p = r.at(3.0);
        assert_eq!(p, Vec3::new(3.0, 6.0, 9.0));

    }


    // test for function returns at Origin
    #[test]
    fn test_zero_test_Origin() {
        let origin = Vec3:: new(6.0, -1.0, 2.0);
    }

    #[test]
    fn test_at_negative_t() {
        let r = Ray::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 1.0, 1.0));
        let p = r.at(-2.0);
        assert_eq!(p, Vec3::new(-2.0, -2.0, -2.0));

    }
    #[test]
    fn test_transform_translation() {
        let r = Ray::new(Vec3:: new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
        let translate = Mat4::translation(2.0, 3.0, 4.0);
        let transformed = r.transform(&translate);

        // Origin to be translated.
        assert_eq!(transformed.origin(), Vec3::new(3.0, 3.0, 4.0));

        assert_eq!(transformed.direction(), Vec3::new(0.0, 1.0, 0.0));
    }   
    #[test]
    fn test_transform_scaler() {
        let r = Ray::new(Vec3::new(1.0, 2.0, 3.0), Vec3:: new(1.0, 1.0, 1.0));
        let scale = Mat4::scaler(3.0, 3.0, 3.0);
        let transformed = r.transform(&scale);

        assert_eq!(transformed.origin(), Vec3::new(3.0, 6.0, 9.0));
        assert_eq!(transformed.direction(), Vec3::new(3.0, 3.0, 3.0));

    }

    #[test]
    fn test_display() {
        let r = Ray::new(Vec3::new(2.0, 2.0, 3.0), Vec3::new(0.0, 0.0, -1.0));
        let outputValues = format!("{}", r);

        assert_eq!(
            outputValues,
            "Ray Status - Origin: (2, 2, 3), Direction: (0, 0, -1)"
        )
    }


}