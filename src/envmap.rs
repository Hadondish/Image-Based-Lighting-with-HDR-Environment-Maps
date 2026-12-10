// Environment map: an HDR photograph of all the light arriving at one place,
// stored by DIRECTION (IBL lecture, slides 4-8).
//
// Lookup for a unit direction d:
//   phi   = atan2(d.x, -d.z)    angle around the y axis, 0 = straight ahead (-Z)
//   u     = phi / 2PI + 0.5     0..1, left to right
//   theta = acos(d.y)           angle down from straight up
//   v     = theta / PI          0 = top row
//
// This is the globe formula from texture mapping seen from the INSIDE of the
// sphere, which is why it is atan2(d.x, -d.z) and not the globe's
// atan2(d.x, d.z): copying the globe's formula gives a mirrored world.
// `mirrored = true` makes that mistake on purpose, for the bug image.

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
    /// Deliberate bug for the "known artifact" image: flip the atan2 sign,
    /// so the world comes out mirrored left-to-right.
    pub mirrored: bool,
}

impl EnvMap {
    /// Load a Radiance .hdr file, keeping its real (HDR) light values.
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
        Self { width, height, pixels, rotation_deg: 0.0, mirrored: false }
    }

    /// Where direction d lands in the picture.
    pub fn direction_to_uv(&self, d: Vec3) -> (f64, f64) {
        let d = d.normalize();
        let x = if self.mirrored { -d.x } else { d.x }; // the bug: wrong sign
        let phi = x.atan2(-d.z) + self.rotation_deg.to_radians();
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

    /// A test map for checking the lookup (IBL lecture slide 19). Each quarter
    /// of the world has its own color, with white grid lines every 30 degrees:
    ///   ahead (-Z) green, right (+X) red, behind (+Z) blue, left (-X) yellow,
    ///   sky lighter, ground darker.
    /// Rendered with a camera looking down -Z, green must be in the middle of
    /// the background and red on the RIGHT. Red on the left = mirrored lookup.
    pub fn test_grid(width: u32, height: u32) -> Self {
        let mut pixels = Vec::with_capacity((width * height) as usize);
        for j in 0..height {
            for i in 0..width {
                let u = (i as f64 + 0.5) / width as f64;
                let v = (j as f64 + 0.5) / height as f64;
                let phi_deg = (u - 0.5) * 360.0; // 0 = ahead, +90 = right
                let lat_deg = 90.0 - v * 180.0; // +90 = straight up
                let base = if phi_deg.abs() < 45.0 {
                    Color::new(0.1, 0.8, 0.2) // ahead: green
                } else if (45.0..135.0).contains(&phi_deg) {
                    Color::new(0.9, 0.1, 0.1) // right: red
                } else if (-135.0..-45.0).contains(&phi_deg) {
                    Color::new(0.9, 0.8, 0.1) // left: yellow
                } else {
                    Color::new(0.1, 0.25, 0.9) // behind: blue
                };
                let shade = if lat_deg > 0.0 { 1.0 } else { 0.35 }; // ground darker
                let on_grid = |deg: f64| {
                    let r = deg.rem_euclid(30.0);
                    r < 0.8 || r > 29.2
                };
                let c = if on_grid(phi_deg) || on_grid(lat_deg) { Color::new(1.0, 1.0, 1.0) } else { base * shade };
                pixels.push(c);
            }
        }
        Self::from_pixels(width, height, pixels)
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
    fn mirrored_bug_swaps_left_and_right() {
        let mut env = blank();
        env.mirrored = true;
        let (u, _) = env.direction_to_uv(Vec3::new(1.0, 0.0, 0.0));
        assert!((u - 0.25).abs() < 1e-9); // "right" now lands where left belongs
    }

    #[test]
    fn test_grid_puts_red_on_the_right_and_green_ahead() {
        let env = EnvMap::test_grid(360, 180);
        let right = env.environment(Vec3::new(1.0, 0.2, 0.3)); // off the grid lines
        assert!(right.x > 0.8 && right.y < 0.2);
        let ahead = env.environment(Vec3::new(0.1, 0.2, -1.0));
        assert!(ahead.y > 0.7 && ahead.x < 0.2);
    }

    #[test]
    fn up_by_a_hair_is_not_nan() {
        let env = EnvMap::from_pixels(2, 1, vec![Color::new(1.0, 1.0, 1.0); 2]);
        let c = env.environment(Vec3::new(0.0, 1.0000001, 0.0));
        assert!(c.x.is_finite());
    }
}