// The math of mirrors (Shadows and Reflection lecture). Glass comes in step 4.
//
// All directions are unit vectors. `n` is the surface normal on the side the
// ray arrives from, so  d . n < 0.

use crate::vec3::Vec3;

/// Mirror reflection:  r = d - 2 (d . n) n
/// The part of d along the normal is flipped; the part along the surface stays.
pub fn reflect(d: Vec3, n: Vec3) -> Vec3 {
    d - n * (2.0 * d.dot(n))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Vec3, b: Vec3) -> bool {
        (a - b).length() < 1e-9
    }

    #[test]
    fn reflect_45_degrees() {
        // Coming down at 45 degrees onto a floor, leaving up at 45 degrees.
        let d = Vec3::new(1.0, -1.0, 0.0).normalize();
        let r = reflect(d, Vec3::new(0.0, 1.0, 0.0));
        assert!(close(r, Vec3::new(1.0, 1.0, 0.0).normalize()));
    }

    #[test]
    fn straight_in_bounces_straight_back() {
        let r = reflect(Vec3::new(0.0, 0.0, -1.0), Vec3::new(0.0, 0.0, 1.0));
        assert!(close(r, Vec3::new(0.0, 0.0, 1.0)));
    }
}