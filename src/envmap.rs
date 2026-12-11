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
//
// Step 11, importance sampling the map is also a probability table. Each pixel's chance of
// being picked is proportional to its brightness times sin(theta) (rows near
// the poles cover less of the sphere). A diffuse surface can then aim a ray
// straight at the bright lamps instead of waiting for a lucky random ray to
// find them. `sample_direction` picks a direction this way, and `pdf` says
// how likely any given direction was to be picked.

use crate::sampling::Rng;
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
    /// Running totals for picking a row first (row_cdf), then a pixel in
    /// that row (col_cdf): the inverse-CDF method. Built once, at load.
    row_cdf: Vec<f64>,
    col_cdf: Vec<f64>,
    /// Sum of all pixel weights.
    total_weight: f64,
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
        let mut env = Self {
            width,
            height,
            pixels,
            rotation_deg: 0.0,
            mirrored: false,
            row_cdf: Vec::new(),
            col_cdf: Vec::new(),
            total_weight: 0.0,
        };
        env.build_distribution();
        env
    }

    /// Weight of pixel (i, j): how bright it is, times sin(theta) of its row
    /// (a pixel near the top or bottom covers a smaller piece of the sphere).
    fn weight(&self, i: u32, j: u32) -> f64 {
        let theta = PI * (j as f64 + 0.5) / self.height as f64;
        luminance(self.pixels[(j * self.width + i) as usize]).max(0.0) * theta.sin()
    }

    /// Build the running totals:
    ///   col_cdf[j][i] = total weight of row j's pixels before pixel i
    ///   row_cdf[j]    = total weight of all rows above row j
    fn build_distribution(&mut self) {
        let (w, h) = (self.width as usize, self.height as usize);
        self.col_cdf = vec![0.0; h * (w + 1)];
        self.row_cdf = vec![0.0; h + 1];
        for j in 0..h {
            let base = j * (w + 1);
            for i in 0..w {
                self.col_cdf[base + i + 1] = self.col_cdf[base + i] + self.weight(i as u32, j as u32);
            }
            self.row_cdf[j + 1] = self.row_cdf[j] + self.col_cdf[base + w];
        }
        self.total_weight = self.row_cdf[h];
    }

    /// The opposite of direction_to_uv: the unit direction at picture spot (u, v).
    pub fn uv_to_direction(&self, u: f64, v: f64) -> Vec3 {
        let phi = (u - 0.5) * TAU - self.rotation_deg.to_radians();
        let theta = v * PI;
        let x = theta.sin() * phi.sin();
        Vec3::new(if self.mirrored { -x } else { x }, theta.cos(), -theta.sin() * phi.cos())
    }

    /// Pick a direction, brighter directions more often. Returns the
    /// direction and its probability density per steradian (its pdf).
    /// None if the map is completely black.
    pub fn sample_direction(&self, rng: &mut Rng) -> Option<(Vec3, f64)> {
        if self.total_weight <= 0.0 {
            return None;
        }
        let (w, h) = (self.width as usize, self.height as usize);
        // Row first: where does a random number between 0 and the total land
        // in the running totals? (binary search with partition_point)
        let target = rng.next_f64() * self.total_weight;
        let j = self.row_cdf.partition_point(|&c| c <= target).clamp(1, h) - 1;
        // Then a pixel in that row, the same way.
        let row = &self.col_cdf[j * (w + 1)..(j + 1) * (w + 1)];
        let target = rng.next_f64() * row[w];
        let i = row.partition_point(|&c| c <= target).clamp(1, w) - 1;
        // A random spot inside that pixel.
        let u = (i as f64 + rng.next_f64()) / w as f64;
        let v = (j as f64 + rng.next_f64()) / h as f64;
        let d = self.uv_to_direction(u, v);
        let pdf = self.pdf(d);
        if pdf > 0.0 { Some((d, pdf)) } else { None }
    }

    /// Probability density (per steradian) that sample_direction picks d:
    ///   (the pixel's share of the total weight) x (number of pixels)
    ///   / (2 PI^2 sin(theta))   <- the sphere area one unit of (u, v) covers
    pub fn pdf(&self, d: Vec3) -> f64 {
        if self.total_weight <= 0.0 {
            return 0.0;
        }
        let (u, v) = self.direction_to_uv(d);
        let i = (((u - u.floor()) * self.width as f64) as u32).min(self.width - 1);
        let j = ((v.clamp(0.0, 1.0) * self.height as f64) as u32).min(self.height - 1);
        // sin(theta) of THIS direction, not of the row's center: using the
        // row's center made the average come out wrong (a bug I hit).
        let d = d.normalize();
        let sin_theta = (1.0 - d.y * d.y).max(0.0).sqrt().max(1e-9);
        let share = self.weight(i, j) / self.total_weight;
        share * (self.width * self.height) as f64 / (2.0 * PI * PI * sin_theta)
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

/// Brightness of a color as the eye sees it (Rec. 709 weights).
fn luminance(c: Color) -> f64 {
    0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z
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

    /// A small map with one very bright "sun" pixel, rotated, for the tests below.
    fn sunny() -> EnvMap {
        let (w, h) = (32u32, 16u32);
        let mut px = vec![Color::new(0.5, 0.6, 0.9); (w * h) as usize];
        px[(4 * w + 9) as usize] = Color::new(2000.0, 1800.0, 1500.0);
        let mut env = EnvMap::from_pixels(w, h, px);
        env.rotation_deg = 30.0;
        env
    }

    #[test]
    fn uv_to_direction_undoes_direction_to_uv() {
        let env = sunny();
        for d in [Vec3::new(0.3, 0.5, -0.8), Vec3::new(-0.9, -0.2, 0.4), Vec3::new(0.0, 0.1, 1.0)] {
            let d = d.normalize();
            let (u, v) = env.direction_to_uv(d);
            assert!((env.uv_to_direction(u, v) - d).length() < 1e-9);
        }
    }

    #[test]
    fn pdf_integrates_to_one_over_the_sphere() {
        // A probability density must add up to 1 over all directions:
        // average pdf over uniformly spread directions, times 4 PI.
        let env = sunny();
        let mut rng = Rng::new(11);
        let n = 400_000;
        let mut sum = 0.0;
        for _ in 0..n {
            let z = 1.0 - 2.0 * rng.next_f64();
            let a = TAU * rng.next_f64();
            let r = (1.0 - z * z).sqrt();
            sum += env.pdf(Vec3::new(r * a.cos(), z, r * a.sin()));
        }
        let integral = sum / n as f64 * 4.0 * PI;
        assert!((integral - 1.0).abs() < 0.03, "integral = {integral}");
    }

    #[test]
    fn importance_sampling_finds_the_sun() {
        // The sun pixel holds most of the light, so most samples land on it,
        // and every sample's pdf matches pdf().
        let env = sunny();
        let mut rng = Rng::new(5);
        let mut on_sun = 0;
        for _ in 0..2000 {
            let (d, pdf) = env.sample_direction(&mut rng).unwrap();
            assert!((pdf - env.pdf(d)).abs() < 1e-9 * pdf.max(1.0));
            if env.environment(d).x > 100.0 {
                on_sun += 1;
            }
        }
        assert!(on_sun > 1000, "only {on_sun} of 2000 samples found the sun");
    }
}