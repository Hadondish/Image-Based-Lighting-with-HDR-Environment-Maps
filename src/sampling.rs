// Random numbers and random directions (Sampling lecture, IBL lecture slide 15).

use crate::vec3::Vec3;
use std::f64::consts::TAU;

/// A small, fast pseudo-random generator (xorshift64*)
/// Each pixel seeds its own, so the image is the same every run and threads
/// never share one.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        // Mix the seed (splitmix64) so neighboring pixels get unrelated streams.
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        Self { state: z.max(1) }
    }

    /// Uniform random number in [0, 1).
    pub fn next_f64(&mut self) -> f64 {
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        let r = self.state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (r >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A random direction in the hemisphere around `n`, picked more often near
/// the normal than near the horizon, in proportion to cos(theta).
///
/// Recipe (Malley's method): pick a uniform random point on the unit disc,
/// then lift it straight up onto the hemisphere. Because directions already
/// come with probability cos(theta) / PI, the Lambert cosine and the 1/PI
/// cancel: the diffuse estimate is just  albedo * (light found along it).
pub fn cosine_direction(n: Vec3, rng: &mut Rng) -> Vec3 {
    let r = rng.next_f64().sqrt();
    let phi = TAU * rng.next_f64();
    let (x, y) = (r * phi.cos(), r * phi.sin());
    let z = (1.0 - x * x - y * y).max(0.0).sqrt();
    let (t, b) = tangent_frame(n);
    (t * x + b * y + n * z).normalize()
}

/// Two unit vectors perpendicular to n and to each other (Duff et al. 2017).
fn tangent_frame(n: Vec3) -> (Vec3, Vec3) {
    let sign = 1f64.copysign(n.z);
    let a = -1.0 / (sign + n.z);
    let b = n.x * n.y * a;
    (
        Vec3::new(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x),
        Vec3::new(b, sign + n.y * n.y * a, -n.y),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_stay_in_range_and_average_one_half() {
        let mut rng = Rng::new(7);
        let mut sum = 0.0;
        for _ in 0..100_000 {
            let x = rng.next_f64();
            assert!((0.0..1.0).contains(&x));
            sum += x;
        }
        assert!((sum / 100_000.0 - 0.5).abs() < 0.01);
    }

    #[test]
    fn cosine_directions_are_unit_above_the_surface_and_cosine_weighted() {
        let mut rng = Rng::new(42);
        for n in [Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 0.0, -1.0), Vec3::new(1.0, 2.0, 3.0).normalize()] {
            let mut mean_cos = 0.0;
            for _ in 0..50_000 {
                let d = cosine_direction(n, &mut rng);
                assert!((d.length() - 1.0).abs() < 1e-9);
                assert!(d.dot(n) >= 0.0);
                mean_cos += d.dot(n);
            }
            // For cosine-weighted sampling the average cos(theta) is 2/3.
            assert!((mean_cos / 50_000.0 - 2.0 / 3.0).abs() < 0.01);
        }
    }
}