// Environment map: an HDR photograph of all the light arriving at one place,
// stored by DIRECTION - IBL lecture, slides 4-8
//
// Lookup for a unit direction d:
//   phi   = atan2(d.x, -d.z)    angle around the y axis, 0 = straight ahead (-Z)
//   u     = phi / 2PI + 0.5     0..1, left to right
//   theta = acos(d.y)           angle down from straight up
//   v     = theta / PI          0 = top row

use crate::vec3::{Color, Vec3};
use std::f64::consts::{PI, TAU};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct EnvMap {
    width: u32,
    height: u32,
    /// Linear light, top row first. Values can be far above 1 (lamps, the sun).
    pixels: Vec<Color>,
    /// Spin the photograph around the vertical axis, in degrees.
    pub rotation_deg: f64,
}

impl EnvMap {
    // Load a Radiance .hdr file, keeping its real (HDR) light values.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let path = path.as_ref();
        let img = image::open(path)
            .map_err(|e| format!("can't load environment map {}: {e}", path.display()))?
            .to_rgb32f();
        let (width, height) = img.dimensions();
        let pixels = img
            .pixels()
            .map(|p| Color::new(p[0] as f64, p[1] as f64, p[2] as f64))
            .collect();
        Ok(Self::from_pixels(width, height, pixels))
    }

    pub fn from_pixels(width: u32, height: u32, pixels: Vec<Color>) -> Self {
        assert_eq!(pixels.len(), (width * height) as usize, "wrong number of pixels");
        Self { width, height, pixels, rotation_deg: 0.0 }
    }

    // Where direction d lands in the picture.
    pub fn direction_to_uv(&self, d: Vec3) -> (f64, f64) {
        let d = d.normalize();
        let phi = d.x.atan2(-d.z) + self.rotation_deg.to_radians();
        let u = phi / TAU + 0.5;
        // clamp: rounding can make d.y = 1.0000001, and acos of that is NaN
        let theta = d.y.clamp(-1.0, 1.0).acos();
        let v = theta / PI;
        (u, v)
    }

    /// What light arrives from direction d?  (the lecture's environment(d))
    pub fn environment(&self, d: Vec3) -> Color {
        let (u, v) = self.direction_to_uv(d);
        self.sample(u, v)
    }

    /// Bilinear lookup: blend the 4 nearest pixels. u wraps around (left and
    /// right edges are the same direction); v is clamped at the poles.
    pub fn sample(&self, u: f64, v: f64) -> Color {
        let (w, h) = (self.width as f64, self.height as f64);
        let x = (u - u.floor()) * w - 0.5;
        let y = (v.clamp(0.0, 1.0) * h - 0.5).clamp(0.0, h - 1.0);
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let col = |i: f64| i.rem_euclid(w) as u32; // wrap
        let row = |j: f64| j.clamp(0.0, h - 1.0) as u32; // clamp
        let p = |i: f64, j: f64| self.pixels[(row(j) * self.width + col(i)) as usize];
        let top = p(x0, y0) * (1.0 - fx) + p(x0 + 1.0, y0) * fx;
        let bottom = p(x0, y0 + 1.0) * (1.0 - fx) + p(x0 + 1.0, y0 + 1.0) * fx;
        top * (1.0 - fy) + bottom * fy
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blank() -> EnvMap {
        EnvMap::from_pixels(4, 2, vec![Color::new(0.0, 0.0, 0.0); 8])
    }

    #[test]
    fn lecture_worked_example() {
        // Slide 7: d = (0.5, 0.707, -0.5) gives u = 0.625, v = 0.25.
        let (u, v) = blank().direction_to_uv(Vec3::new(0.5, 0.5f64.sqrt(), -0.5));
        assert!((u - 0.625).abs() < 1e-9 && (v - 0.25).abs() < 1e-6);
    }

    #[test]
    fn ahead_is_the_middle_and_right_is_three_quarters() {
        let env = blank();
        let (u, v) = env.direction_to_uv(Vec3::new(0.0, 0.0, -1.0));
        assert!((u - 0.5).abs() < 1e-9 && (v - 0.5).abs() < 1e-9);
        let (u, _) = env.direction_to_uv(Vec3::new(1.0, 0.0, 0.0));
        assert!((u - 0.75).abs() < 1e-9);
    }

    #[test]
    fn up_by_a_hair_is_not_nan() {
        let env = EnvMap::from_pixels(2, 1, vec![Color::new(1.0, 1.0, 1.0); 2]);
        let c = env.environment(Vec3::new(0.0, 1.0000001, 0.0));
        assert!(c.x.is_finite());
    }
}