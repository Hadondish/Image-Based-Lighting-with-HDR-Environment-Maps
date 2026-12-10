// The math of mirrors and glass (Shadows and Reflection, Refraction lectures).
//
// All directions are unit vectors. `n` is the surface normal on the side the
// ray arrives from, so  d . n < 0.

use crate::vec3::Vec3;

/// Mirror reflection:  r = d - 2 (d . n) n
/// The part of d along the normal is flipped; the part along the surface stays.
pub fn reflect(d: Vec3, n: Vec3) -> Vec3 {
    d - n * (2.0 * d.dot(n))
}

/// Snell's law, n1 sin(theta_i) = n2 sin(theta_t), with eta = n1 / n2.
///
///   cos_i  = -d . n
///   sin2_t = eta^2 (1 - cos_i^2)
///   t      = eta d + (eta cos_i - sqrt(1 - sin2_t)) n
///
/// Returns None for total internal reflection (sin2_t > 1): going from a dense
/// medium (glass) to a thin one (air) at a grazing angle, no light gets out.
pub fn refract(d: Vec3, n: Vec3, eta: f64) -> Option<Vec3> {
    let cos_i = (-d.dot(n)).min(1.0);
    let sin2_t = eta * eta * (1.0 - cos_i * cos_i);
    if sin2_t > 1.0 {
        return None;
    }
    let cos_t = (1.0 - sin2_t).sqrt();
    Some(d * eta + n * (eta * cos_i - cos_t))
}

/// Fresnel reflectance by Schlick's approximation (Schlick 1994): the
/// fraction of light a glass surface REFLECTS (the rest goes through).
///
///   R0 = ((n1 - n2) / (n1 + n2))^2      (4% for glass, straight on)
///   R  = R0 + (1 - R0)(1 - cos)^5       (rises to 100% at grazing angles)
///
/// Going from the denser side (n1 > n2) the cosine of the transmitted angle
/// is used instead, and total internal reflection gives R = 1.
pub fn schlick(cos_i: f64, n1: f64, n2: f64) -> f64 {
    let r0 = ((n1 - n2) / (n1 + n2)).powi(2);
    let mut cos = cos_i.clamp(0.0, 1.0);
    if n1 > n2 {
        let eta = n1 / n2;
        let sin2_t = eta * eta * (1.0 - cos * cos);
        if sin2_t > 1.0 {
            return 1.0; // total internal reflection
        }
        cos = (1.0 - sin2_t).sqrt();
    }
    r0 + (1.0 - r0) * (1.0 - cos).powi(5)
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
    fn straight_in_goes_straight_through() {
        let d = Vec3::new(0.0, -1.0, 0.0);
        let t = refract(d, Vec3::new(0.0, 1.0, 0.0), 1.0 / 1.5).unwrap();
        assert!(close(t, d));
    }

    #[test]
    fn snells_law_holds() {
        // 45 degrees from air into glass: sin(theta_t) = sin(45) / 1.5
        let d = Vec3::new(1.0, -1.0, 0.0).normalize();
        let t = refract(d, Vec3::new(0.0, 1.0, 0.0), 1.0 / 1.5).unwrap();
        assert!((t.x - 45f64.to_radians().sin() / 1.5).abs() < 1e-9);
        assert!((t.length() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn total_internal_reflection_from_inside_glass() {
        // Inside glass at 60 degrees: past the critical angle asin(1/1.5) = 41.8.
        let d = Vec3::new(60f64.to_radians().sin(), 60f64.to_radians().cos(), 0.0);
        let n = Vec3::new(0.0, -1.0, 0.0); // faces back toward the incoming ray
        assert!(refract(d, n, 1.5).is_none());
        assert_eq!(schlick(60f64.to_radians().cos(), 1.5, 1.0), 1.0);
    }

    #[test]
    fn schlick_head_on_and_grazing() {
        assert!((schlick(1.0, 1.0, 1.5) - 0.04).abs() < 1e-12); // 4% straight on
        assert!(schlick(0.0, 1.0, 1.5) > 0.999); // almost a mirror at grazing angles
    }

    #[test]
    fn straight_in_bounces_straight_back() {
        let r = reflect(Vec3::new(0.0, 0.0, -1.0), Vec3::new(0.0, 0.0, 1.0));
        assert!(close(r, Vec3::new(0.0, 0.0, 1.0)));
    }
}