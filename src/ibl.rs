// Image-based lighting: color a ray using only the environment map.
// IBL lecture slide 17;
//
// There are no lights and no shadow rays here. Every ray either hits
// something, which sends ONE new ray onward, or escapes:
//   miss     -> environment(d): the light from the photograph in that direction
//   mirror   -> tint * (what the reflected ray sees)
//   glass    -> Fresnel chance F to reflect, otherwise refract (Snell)
//   diffuse  -> albedo * (what ONE random ray from the surface sees)
//   thin glass (car windows) -> Fresnel chance to reflect, otherwise straight through
//   coated (car paint)       -> Fresnel chance of a mirror reflection, otherwise diffuse
//
// One random path is a very noisy guess; the render loop averages many per
// pixel (render_ibl). A diffuse ray that runs into another object doesn't
// reach the sky, which is where the soft shadows come from.
//
// Step 11, importance sampling + MIS (Veach and Guibas 1995): at a diffuse
// surface we ALSO aim one ray at a direction picked by brightness from the
// map (mostly the street lamps and neon). That gives two estimates of the
// same light:
//   aimed ray   (pdf_light from the map)   good at the small, bright lamps
//   random ray  (pdf_bsdf = cos / PI)      good at the big, dim sky
// Each is weighted by the power heuristic
//   w = pdf_this^2 / (pdf_light^2 + pdf_bsdf^2)
// so the two weights add up to 1 and no light is counted twice.

use crate::material::Surface;
use crate::optics::{reflect, refract, schlick};
use crate::ray::Ray;
use crate::sampling::{cosine_direction, Rng};
use crate::scene::Scene;
use crate::vec3::{Color, Vec3};
use std::f64::consts::PI;

/// Most bounces a path may take. Past this, the path gives black.
const MAX_DEPTH: u32 = 8;

/// Start new rays this far off the surface, so a new ray can't hit
/// the surface it starts on (the epsilon fix for "acne").
const RAY_OFFSET: f64 = 1e-4;

/// Firefly fix (lecture slide 20): no single light sample gathered by a
/// diffuse bounce may be brighter than this. Step 11 (importance sampling)
/// is the real cure; this is the quick patch.
const FIREFLY_CLAMP: f64 = 20.0;

/// What light comes back along `ray`?
pub fn trace_ibl(scene: &Scene, ray: &Ray, rng: &mut Rng, depth: u32) -> Color {
    trace_path(scene, ray, rng, depth, None)
}

/// `from_diffuse` is Some(pdf_bsdf) when this ray is the random ray of a
/// diffuse bounce with importance sampling on: if it escapes, its light gets
/// the MIS weight (the aimed ray already counted the rest).
fn trace_path(scene: &Scene, ray: &Ray, rng: &mut Rng, depth: u32, from_diffuse: Option<f64>) -> Color {
    if depth > MAX_DEPTH {
        return Color::new(0.0, 0.0, 0.0);
    }

    // MISS: the ray escapes into the world. The image is the light.
    let Some(hit) = scene.closest_hit(ray) else {
        let light = scene.environment(ray.direction());
        return match (from_diffuse, &scene.env) {
            (Some(pdf_bsdf), Some(env)) => light * power_heuristic(pdf_bsdf, env.pdf(ray.direction())),
            _ => light,
        };
    };

    let d = ray.direction().normalize();
    let n = hit.normal; // faces the incoming ray
    let m = hit.material;
    let above = hit.point + n * RAY_OFFSET; // start new rays just off the surface
    let below = hit.point - n * RAY_OFFSET; // ... or just inside it (glass)

    match m.surface {
        Surface::Mirror => {
            let bounced = Ray::new(above, reflect(d, n));
            m.specular * trace_path(scene, &bounced, rng, depth + 1, None)
        }

        Surface::Glass { ior } => {
            // Entering: air (1.0) -> glass (ior). Leaving: glass -> air.
            let (n1, n2) = if hit.front_face { (1.0, ior) } else { (ior, 1.0) };
            let f = schlick(-d.dot(n), n1, n2); // fraction reflected (1.0 on TIR)
            // Instead of tracing BOTH rays and blending (step 4), pick ONE:
            // reflect with probability f, otherwise refract. Averaged over
            // many samples it's the same blend, at half the cost per path.
            match refract(d, n, n1 / n2) {
                Some(t) if rng.next_f64() >= f => {
                    // Color is picked up once, on the way in.
                    let tint = if hit.front_face { m.diffuse } else { Color::new(1.0, 1.0, 1.0) };
                    tint * trace_path(scene, &Ray::new(below, t.normalize()), rng, depth + 1, None)
                }
                _ => trace_path(scene, &Ray::new(above, reflect(d, n)), rng, depth + 1, None),
            }
        }

        Surface::ThinGlass { ior } => {
            // A window: one surface, no thickness. Reflect with the Fresnel
            // chance, otherwise go straight through (picking up the tint).
            let f = schlick(-d.dot(n), 1.0, ior);
            if rng.next_f64() < f {
                trace_path(scene, &Ray::new(above, reflect(d, n)), rng, depth + 1, None)
            } else {
                m.diffuse * trace_path(scene, &Ray::new(below, d), rng, depth + 1, None)
            }
        }

        Surface::Coated { ior } => {
            // Car paint: a clear coat over colored paint. The coat reflects
            // like glass (Fresnel: little straight on, a lot at grazing
            // angles); the rest of the light reaches the paint (diffuse).
            let f = schlick(-d.dot(n), 1.0, ior);
            let shine = |rng: &mut Rng| trace_path(scene, &Ray::new(above, reflect(d, n)), rng, depth + 1, None);
            if depth == 0 {
                // Seen directly by the camera: trace BOTH and blend by Fresnel
                // (less grain on the car than a coin flip, only at the first hit).
                shine(rng) * f + diffuse_bounce(scene, above, n, m.diffuse, rng, depth) * (1.0 - f)
            } else if rng.next_f64() < f {
                shine(rng)
            } else {
                diffuse_bounce(scene, above, n, m.diffuse, rng, depth)
            }
        }

        Surface::Diffuse => diffuse_bounce(scene, above, n, m.diffuse, rng, depth),
    }
}

/// A matte surface collects light from its whole hemisphere.
///
/// 1. (step 11) The aimed ray: pick a direction from the map by brightness.
///    If it is above the surface and nothing blocks it, its light counts as
///    Lambert (cos / PI) x light / pdf_light, times its MIS weight.
/// 2. The random ray (step 5): picked more often near the normal
///    (cosine-weighted), so the Lambert cos / PI cancels with its pdf and the
///    estimate is just the light found. With importance sampling, it gets
///    its MIS weight in trace_path if it escapes.
fn diffuse_bounce(scene: &Scene, origin: Vec3, n: Vec3, albedo: Color, rng: &mut Rng, depth: u32) -> Color {
    let mut total = Color::new(0.0, 0.0, 0.0);
    let mis = match &scene.env {
        Some(env) if scene.importance_sampling => Some(env),
        _ => None,
    };

    // 1. The aimed ray (only with importance sampling).
    if let Some(env) = mis {
        if let Some((dir, pdf_light)) = env.sample_direction(rng) {
            let cos = dir.dot(n);
            if cos > 0.0 && !scene.blocked(&Ray::new(origin, dir)) {
                let pdf_bsdf = cos / PI;
                let light = env.environment(dir) * (pdf_bsdf / pdf_light * power_heuristic(pdf_light, pdf_bsdf));
                total = total + limit(light, FIREFLY_CLAMP);
            }
        }
    }

    // 2. The random ray.
    let dir = cosine_direction(n, rng);
    let pdf_bsdf = dir.dot(n).max(1e-12) / PI;
    let from_diffuse = if mis.is_some() { Some(pdf_bsdf) } else { None };
    let found = trace_path(scene, &Ray::new(origin, dir), rng, depth + 1, from_diffuse);
    albedo * (total + limit(found, FIREFLY_CLAMP))
}

/// Veach's power heuristic: the weight for the estimate whose pdf is `a`,
/// when the other method's pdf for the same direction is `b`.
fn power_heuristic(a: f64, b: f64) -> f64 {
    let (a2, b2) = (a * a, b * b);
    if a2 + b2 == 0.0 { 0.0 } else { a2 / (a2 + b2) }
}

/// Scale a sample down so no channel is above `max` (keeps its color).
fn limit(c: Color, max: f64) -> Color {
    let biggest = c.x.max(c.y).max(c.z);
    if biggest > max { c * (max / biggest) } else { c }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envmap::EnvMap;
    use crate::material::Material;
    use crate::plane::Plane;
    use crate::sphere::Sphere;
    use crate::vec3::Vec3;

    fn black() -> Color {
        Color::new(0.0, 0.0, 0.0)
    }

    fn sky(c: f64) -> EnvMap {
        EnvMap::from_pixels(1, 1, vec![Color::new(c, c, c)])
    }

    /// Average of n paths along one ray.
    fn average(scene: &Scene, ray: &Ray, n: u32) -> Color {
        let mut rng = Rng::new(1);
        let mut sum = black();
        for _ in 0..n {
            sum = sum + trace_ibl(scene, ray, &mut rng, 0);
        }
        sum * (1.0 / n as f64)
    }

    #[test]
    fn miss_returns_the_map() {
        let mut scene = Scene::new(black(), black());
        scene.set_environment(EnvMap::from_pixels(1, 1, vec![Color::new(3.0, 2.0, 1.0)]));
        let ray = Ray::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -1.0));
        assert_eq!(average(&scene, &ray, 1), Color::new(3.0, 2.0, 1.0));
    }

    #[test]
    fn mirror_reflects_the_map_times_its_tint() {
        let mut scene = Scene::new(black(), black());
        scene.set_environment(sky(2.0));
        scene.add(Sphere::new(Vec3::new(0.0, 0.0, -5.0), 1.0, Material::mirror(Color::new(0.9, 0.9, 0.9))));
        let ray = Ray::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -1.0));
        assert!((average(&scene, &ray, 1).x - 1.8).abs() < 1e-9);
    }

    #[test]
    fn white_furnace_test() {
        // The classic path-tracer check: a matte floor with albedo 0.5 under
        // a uniform sky of 1.0 sees sky in every direction, so it must come
        // out at exactly 0.5 - every single sample, not just on average.
        let mut scene = Scene::new(black(), black());
        scene.set_environment(sky(1.0));
        scene.add(Plane::ground(0.0, Material::lambert(Color::new(0.5, 0.5, 0.5))));
        let ray = Ray::new(Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, -1.0, 0.0));
        scene.importance_sampling = false;
        let mut rng = Rng::new(3);
        for _ in 0..200 {
            let c = trace_ibl(&scene, &ray, &mut rng, 0);
            assert!((c.x - 0.5).abs() < 1e-9, "got {c}");
        }
        // Step 11: with importance sampling, single samples vary, but the
        // average must still be 0.5 (MIS adds no bias).
        scene.importance_sampling = true;
        let c = average(&scene, &ray, 20_000);
        assert!((c.x - 0.5).abs() < 0.01, "got {c}");
    }

    #[test]
    fn importance_sampling_agrees_with_plain_sampling_and_is_less_noisy() {
        // Ground under a map with a small, very bright lamp: both methods
        // must give the same average light, and MIS much less spread.
        // (Lamp at 19: bright, but under the firefly clamp of 20, so the clamp
        // doesn't change either answer.)
        let (w, h) = (64u32, 32u32);
        let mut px = vec![Color::new(0.3, 0.3, 0.3); (w * h) as usize];
        for (i, j) in [(40, 8), (41, 8), (40, 9), (41, 9)] {
            px[(j * w + i) as usize] = Color::new(19.0, 19.0, 19.0);
        }
        let mut scene = Scene::new(black(), black());
        scene.set_environment(EnvMap::from_pixels(w, h, px));
        scene.add(Plane::ground(0.0, Material::lambert(Color::new(0.5, 0.5, 0.5))));
        let ray = Ray::new(Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, -1.0, 0.0));
        let mut stats = |importance: bool| {
            scene.importance_sampling = importance;
            let mut rng = Rng::new(9);
            let n = 40_000;
            let samples: Vec<f64> = (0..n).map(|_| trace_ibl(&scene, &ray, &mut rng, 0).x).collect();
            let mean = samples.iter().sum::<f64>() / n as f64;
            let var = samples.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / n as f64;
            (mean, var)
        };
        let (plain_mean, plain_var) = stats(false);
        let (mis_mean, mis_var) = stats(true);
        assert!((plain_mean - mis_mean).abs() < 0.03 * mis_mean, "plain {plain_mean} vs MIS {mis_mean}");
        assert!(mis_var * 3.0 < plain_var, "variance: plain {plain_var}, MIS {mis_var}");
    }

    #[test]
    fn power_heuristic_weights_add_up_to_one() {
        for (a, b) in [(1.0, 1.0), (0.2, 5.0), (300.0, 0.01)] {
            assert!((power_heuristic(a, b) + power_heuristic(b, a) - 1.0).abs() < 1e-12);
        }
        assert_eq!(power_heuristic(0.0, 0.0), 0.0);
    }

    #[test]
    fn something_above_casts_a_soft_shadow() {
        // A black ball over the floor blocks part of the sky: darker under it.
        let mut scene = Scene::new(black(), black());
        scene.set_environment(sky(1.0));
        scene.add(Plane::ground(0.0, Material::lambert(Color::new(0.5, 0.5, 0.5))));
        scene.add(Sphere::new(Vec3::new(0.0, 1.2, 0.0), 1.0, Material::lambert(black())));
        let from = Vec3::new(3.0, 3.0, 3.0);
        let under = Ray::new(from, (Vec3::new(0.0, 0.0, 0.0) - from).normalize());
        assert!(average(&scene, &under, 4000).x < 0.4);
    }

    #[test]
    fn clear_glass_keeps_a_uniform_sky_uniform() {
        let mut scene = Scene::new(black(), black());
        scene.set_environment(sky(1.0));
        scene.add(Sphere::new(Vec3::new(0.0, 0.0, -5.0), 1.0, Material::glass(1.5, Color::new(1.0, 1.0, 1.0))));
        let ray = Ray::new(Vec3::new(0.0, 0.3, 0.0), Vec3::new(0.0, 0.0, -1.0));
        assert!((average(&scene, &ray, 200).x - 1.0).abs() < 1e-9);
    }

    #[test]
    fn two_facing_mirrors_stop_after_max_depth() {
        let mut scene = Scene::new(black(), black());
        scene.set_environment(sky(1.0));
        let chrome = Material::mirror(Color::new(1.0, 1.0, 1.0));
        scene.add(Sphere::new(Vec3::new(0.0, 0.0, -3.0), 1.0, chrome));
        scene.add(Sphere::new(Vec3::new(0.0, 0.0, 3.0), 1.0, chrome));
        let ray = Ray::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -1.0));
        assert_eq!(average(&scene, &ray, 1), black());
    }

    #[test]
    fn clamp_limits_a_firefly() {
        assert_eq!(limit(Color::new(2000.0, 1000.0, 0.0), 20.0), Color::new(20.0, 10.0, 0.0));
        assert_eq!(limit(Color::new(5.0, 1.0, 0.0), 20.0), Color::new(5.0, 1.0, 0.0));
    }
}