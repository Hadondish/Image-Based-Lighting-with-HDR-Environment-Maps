// Procedural asphalt: a texture computed from the hit point instead of read
// from an image (Texture Mapping lecture: procedural textures; Perlin 1985).
//
// Real asphalt is dark tar with small stones mixed in, worn unevenly. Built
// here from value noise, layered at several sizes:
//
//   wear     blotches a few meters across, lighter and darker
//   grain    a fine mottle, a few centimeters across
//   stones   about 1 in 12 tiny cells is a lighter grey stone chip
//   stains   a few faint darker patches
//   paint    white parking-space lines (worn at the edges)
//   puddles  (optional) where large-scale noise is high, rainwater lies on
//            the asphalt; `is_puddle` marks those spots and AsphaltGround
//            gives them a water material
//
// `AsphaltGround` is the ground plane that uses it: a normal Plane whose
// texture_color is the asphalt color at the hit point.
// Coordinates are world (x, z) in meters, the car is ~4.5 long along X.
// The result is the asphalt's albedo (its diffuse color).

use crate::material::{Material, Surface};
use crate::plane::Plane;
use crate::ray::Ray;
use crate::shape::Shape;
use crate::transform::Transform;
use crate::vec3::{Color, Vec3};

/// A repeatable pseudo-random number 0..1 for integer cell (i, j).
fn hash(i: i64, j: i64, seed: u64) -> f64 {
    let mut h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (j as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ seed.wrapping_mul(0x1656_67B1_9E37_79F9);
    h ^= h >> 31;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 29;
    (h >> 11) as f64 / (1u64 << 53) as f64
}

/// Value noise: random values at grid corners, smoothly blended between.
fn value_noise(x: f64, z: f64, seed: u64) -> f64 {
    let (i, j) = (x.floor() as i64, z.floor() as i64);
    let (fx, fz) = (x - x.floor(), z - z.floor());
    let smooth = |t: f64| t * t * (3.0 - 2.0 * t); // smoothstep: no visible grid
    let (sx, sz) = (smooth(fx), smooth(fz));
    let a = hash(i, j, seed) * (1.0 - sx) + hash(i + 1, j, seed) * sx;
    let b = hash(i, j + 1, seed) * (1.0 - sx) + hash(i + 1, j + 1, seed) * sx;
    a * (1.0 - sz) + b * sz
}

/// Fractal noise: several layers of value noise, each twice as fine and half
/// as strong ("octaves"). Returns roughly 0..1.
fn fbm(x: f64, z: f64, octaves: u32, seed: u64) -> f64 {
    let (mut sum, mut amp, mut freq, mut norm) = (0.0, 1.0, 1.0, 0.0);
    for o in 0..octaves {
        sum += amp * value_noise(x * freq, z * freq, seed + o as u64);
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    sum / norm
}

/// Asphalt albedo at world position (x, z).
pub fn asphalt_color(x: f64, z: f64, with_lines: bool) -> Color {
    // Base tar: dark grey, very slightly warm.
    let base = Color::new(0.085, 0.083, 0.080);

    // Wear: large soft blotches, +-25%.
    let wear = 0.75 + 0.5 * fbm(x * 0.35, z * 0.35, 4, 1);
    // Grain: fine mottle at ~3 cm, +-20%.
    let grain = 0.8 + 0.4 * fbm(x * 30.0, z * 30.0, 2, 7);
    let mut c = base * (wear * grain);

    // Stones: cells ~1.2 cm; about 1 in 12 is a lighter chip.
    let (ci, cj) = ((x * 80.0).floor() as i64, (z * 80.0).floor() as i64);
    let pick = hash(ci, cj, 21);
    if pick < 0.08 {
        // lighter than the tar, but not so much that they sparkle like noise
        let shade = 0.11 + 0.06 * hash(ci, cj, 22);
        c = Color::new(shade, shade * 0.98, shade * 0.95);
    }

    // Stains: a few faint, soft-edged darker patches where fbm is high.
    // Kept subtle (at most 15% darker), so they read as worn asphalt and not
    // as black blotches that look like a rendering error.
    let stain = fbm(x * 0.6 + 40.0, z * 0.6 - 13.0, 3, 31);
    if stain > 0.68 {
        let t = ((stain - 0.68) / 0.12).min(1.0);
        c = c * (1.0 - 0.15 * t);
    }

    if with_lines {
        if let Some(paint) = parking_line(x, z) {
            // Worn paint: the asphalt shows through in places.
            let worn = fbm(x * 12.0, z * 12.0, 3, 41);
            let cover = ((worn - 0.25) / 0.2).clamp(0.0, 1.0) * paint;
            c = c * (1.0 - cover) + Color::new(0.62, 0.62, 0.6) * cover;
        }
    }
    c
}

/// Is there a puddle at world position (x, z)? Low-frequency noise above a
/// threshold gives irregular, rounded puddles a meter or two across.
pub fn is_puddle(x: f64, z: f64) -> bool {
    fbm(x * 0.32 + 7.0, z * 0.32 + 3.0, 4, 57) > 0.55
}

/// Coverage (0..1) of white parking lines: two long lines either side of the
/// car (parallel to X) and a short end line behind it.
fn parking_line(x: f64, z: f64) -> Option<f64> {
    let half_width = 0.06; // 12 cm lines
    let soft = |d: f64| ((half_width - d) / 0.01).clamp(0.0, 1.0); // anti-aliased edge
    let mut cover: f64 = 0.0;
    for line_z in [-1.75, 1.75] {
        if (-3.4..2.9).contains(&x) {
            cover = cover.max(soft((z - line_z).abs()));
        }
    }
    if (-1.75 - half_width..1.75 + half_width).contains(&z) {
        cover = cover.max(soft((x + 3.4).abs()));
    }
    if cover > 0.0 { Some(cover) } else { None }
}

/// The asphalt ground: an infinite plane at height y. Its material is white
/// Lambert, and texture_color multiplies that by the asphalt color, the same
/// way the Earth texture worked (shape.rs: `material.diffuse * tex_color`).
pub struct AsphaltGround {
    plane: Plane,
    lines: bool,
    /// Rain puddles: spots where the surface is water.
    puddles: bool,
}

impl AsphaltGround {
    pub fn new(y: f64, lines: bool, puddles: bool) -> Self {
        Self {
            plane: Plane::ground(y, Material::lambert(Color::new(1.0, 1.0, 1.0))),
            lines,
            puddles,
        }
    }
}

impl Shape for AsphaltGround {
    fn transform(&self) -> &Transform {
        self.plane.transform()
    }

    fn material(&self) -> &Material {
        self.plane.material()
    }

    fn local_intersect(&self, ray: &Ray, t_min: f64, t_max: f64) -> Option<(f64, Vec3)> {
        self.plane.local_intersect(ray, t_min, t_max)
    }

    /// Part 0 = dry asphalt, part 1 = puddle (only when puddles are on).
    fn local_intersect_part(&self, ray: &Ray, t_min: f64, t_max: f64) -> Option<(f64, Vec3, usize)> {
        let (t, n) = self.local_intersect(ray, t_min, t_max)?;
        let p = ray.at(t);
        let part = if self.puddles && is_puddle(p.x, p.z) { 1 } else { 0 };
        Some((t, n, part))
    }

    /// A puddle is a flat water surface over the asphalt: a clear coat with
    /// water's index of refraction (1.33). Fresnel makes it reflect strongly
    /// at the low angles the camera sees it from, so it mirrors the city.
    /// Underneath, the asphalt is darker (55%) because it is wet.
    fn part_material(&self, part: usize) -> Material {
        if part == 1 {
            Material {
                surface: Surface::Coated { ior: 1.33 },
                ..Material::lambert(Color::new(0.55, 0.55, 0.55))
            }
        } else {
            *self.material()
        }
    }

    /// The ground is only moved up or down, so the local (x, z) are the
    /// world (x, z) in meters.
    fn texture_color(&self, p: Vec3) -> Option<Color> {
        Some(asphalt_color(p.x, p.z, self.lines))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_place_same_color() {
        assert_eq!(asphalt_color(1.234, -5.6, true), asphalt_color(1.234, -5.6, true));
    }

    #[test]
    fn asphalt_is_dark_and_varied() {
        let mut lo: f64 = 1.0;
        let mut hi: f64 = 0.0;
        let mut sum = 0.0;
        let n = 10_000;
        for k in 0..n {
            let (x, z) = ((k % 100) as f64 * 0.137 + 10.0, (k / 100) as f64 * 0.113 + 10.0);
            let c = asphalt_color(x, z, false);
            lo = lo.min(c.x);
            hi = hi.max(c.x);
            sum += c.x;
            assert!(c.x >= 0.0 && c.x < 0.35);
        }
        let mean = sum / n as f64;
        assert!(mean > 0.05 && mean < 0.13, "mean albedo {mean}"); // real asphalt: ~0.05-0.15
        assert!(hi - lo > 0.07); // stones and wear make it uneven
    }

    #[test]
    fn parking_lines_are_white() {
        assert!(parking_line(0.0, 1.75).is_some());
        assert!(parking_line(0.0, 0.0).is_none());
        // Somewhere along the line the paint isn't worn through: bright.
        let brightest = (0..200).map(|k| asphalt_color(k as f64 * 0.02 - 2.0, 1.75, true).x).fold(0.0, f64::max);
        assert!(brightest > 0.5);
    }

    #[test]
    fn ground_hit_gets_the_asphalt_color() {
        let ground = AsphaltGround::new(0.0, false, false);
        let ray = Ray::new(Vec3::new(2.0, 3.0, -1.0), Vec3::new(0.0, -1.0, 0.0));
        let hit = ground.hit(&ray, 1e-4, f64::INFINITY).unwrap();
        assert!((hit.t - 3.0).abs() < 1e-9);
        let expected = asphalt_color(2.0, -1.0, false);
        assert!((hit.material.diffuse.x - expected.x).abs() < 1e-9);
    }

    #[test]
    fn puddles_are_water_and_only_when_turned_on() {
        // find a spot that is a puddle
        let mut spot = None;
        'search: for i in 0..200 {
            for j in 0..200 {
                let (x, z) = (i as f64 * 0.1 - 10.0, j as f64 * 0.1 - 10.0);
                if is_puddle(x, z) {
                    spot = Some((x, z));
                    break 'search;
                }
            }
        }
        let (x, z) = spot.expect("no puddle anywhere in a 20 m square");
        let down = Ray::new(Vec3::new(x, 2.0, z), Vec3::new(0.0, -1.0, 0.0));
        let wet = AsphaltGround::new(0.0, false, true).hit(&down, 1e-4, f64::INFINITY).unwrap();
        assert!(matches!(wet.material.surface, Surface::Coated { .. }));
        let dry = AsphaltGround::new(0.0, false, false).hit(&down, 1e-4, f64::INFINITY).unwrap();
        assert!(!matches!(dry.material.surface, Surface::Coated { .. }));
    }
}