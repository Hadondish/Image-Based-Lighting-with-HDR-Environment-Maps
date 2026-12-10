// Texture, UV lookup by color


use crate::vec3::{Color, Vec3};
use std::f64::consts::PI;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Texture {
    width: u32,
    height: u32,
    pixels: Vec<Color>, // row-major, top row first, values 0..1
}

impl Texture {
    // Load a .jpg or .png file.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let path = path.as_ref();
        let img = image::open(path)
            .map_err(|e| format!("can't load texture {}: {e}", path.display()))?
            .to_rgb8();
        let (width, height) = img.dimensions();
        let pixels = img
            .pixels()
            .map(|p| Color::new(p[0] as f64 / 255.0, p[1] as f64 / 255.0, p[2] as f64 / 255.0))
            .collect();
        Ok(Self { width, height, pixels })
    }

    // Build a texture from the  colors directly
    #[allow(dead_code)]
    pub fn from_pixels(width: u32, height: u32, pixels: Vec<Color>) -> Self {
        assert_eq!(pixels.len(), (width * height) as usize, "wrong number of pixels");
        Self { width, height, pixels }
    }

    fn pixel(&self, x: u32, y: u32) -> Color {
        self.pixels[(y * self.width + x) as usize]
    }

   // Look up pixel
    pub fn sample(&self, u: f64, v: f64) -> Color {
        let u = u - u.floor(); // wrap into [0, 1)
        let v = v.clamp(0.0, 1.0);
        let x = ((u * self.width as f64) as u32).min(self.width - 1);
        let y = ((v * self.height as f64) as u32).min(self.height - 1);
        self.pixel(x, y)
    }
}

// Spherical for point
pub fn sphere_uv(p: Vec3) -> (f64, f64) {
    let p = p.normalize();
    let alpha = p.x.atan2(p.z);
    let theta = p.y.clamp(-1.0, 1.0).acos();
    (0.5 + alpha / (2.0 * PI), theta / PI)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn poles_are_top_and_bottom_of_the_map() {
        let (_, v) = sphere_uv(Vec3::new(0.0, 1.0, 0.0));
        assert!(close(v, 0.0)); // north pole -> top row
        let (_, v) = sphere_uv(Vec3::new(0.0, -1.0, 0.0));
        assert!(close(v, 1.0)); // south pole -> bottom row
    }

    #[test]
    fn equator_front_is_middle_of_map() {
        let (u, v) = sphere_uv(Vec3::new(0.0, 0.0, 1.0));
        assert!(close(u, 0.5) && close(v, 0.5));
    }

    #[test]
    fn u_grows_to_the_right_seen_from_the_front() {
        // Camera on +Z looking at the sphere: screen-right is +X.
        let (u_mid, _) = sphere_uv(Vec3::new(0.0, 0.0, 1.0));
        let (u_right, _) = sphere_uv(Vec3::new(1.0, 0.0, 0.0));
        assert!(close(u_right, 0.75));
        assert!(u_right > u_mid); // not mirrored
    }

    #[test]
    fn sample_picks_the_right_quadrant() {
        // 2x2 image: red green / blue white
        let r = Color::new(1.0, 0.0, 0.0);
        let g = Color::new(0.0, 1.0, 0.0);
        let b = Color::new(0.0, 0.0, 1.0);
        let w = Color::new(1.0, 1.0, 1.0);
        let tex = Texture::from_pixels(2, 2, vec![r, g, b, w]);
        assert_eq!(tex.sample(0.25, 0.25), r); // top-left
        assert_eq!(tex.sample(0.75, 0.25), g); // top-right
        assert_eq!(tex.sample(0.25, 0.75), b); // bottom-left
        assert_eq!(tex.sample(0.75, 0.75), w); // bottom-right
        assert_eq!(tex.sample(0.999, 1.0), w); // bottom edge (v = 1) stays in range
        assert_eq!(tex.sample(1.25, 0.25), r); // u wraps around
    }
}