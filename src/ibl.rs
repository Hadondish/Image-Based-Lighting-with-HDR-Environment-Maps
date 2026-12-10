// Image-based lighting: color a ray using only the environment map.
// (IBL lecture slide 17)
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

use crate::material::Surface;
use crate::optics::{reflect, refract, schlick};
use crate::ray::Ray;
use crate::sampling::{cosine_direction, Rng};
use crate::scene::Scene;
use crate::vec3::Color;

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
    if depth > MAX_DEPTH {
        return Color::new(0.0, 0.0, 0.0);
    }

    // MISS: the ray escapes into the world. The image is the light.
    let Some(hit) = scene.closest_hit(ray) else {
        return scene.environment(ray.direction());
    };

    let d = ray.direction().normalize();
    let n = hit.normal; // faces the incoming ray
    let m = hit.material;
    let above = hit.point + n * RAY_OFFSET; // start new rays just off the surface
    let below = hit.point - n * RAY_OFFSET; // ... or just inside it (glass)

    match m.surface {
        Surface::Mirror => {
            let bounced = Ray::new(above, reflect(d, n));
            m.specular * trace_ibl(scene, &bounced, rng, depth + 1)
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
                    tint * trace_ibl(scene, &Ray::new(below, t.normalize()), rng, depth + 1)
                }
                _ => trace_ibl(scene, &Ray::new(above, reflect(d, n)), rng, depth + 1),
            }
        }

        Surface::ThinGlass { ior } => {
            // A window: one surface, no thickness. Reflect with the Fresnel
            // chance, otherwise go straight through (picking up the tint).
            let f = schlick(-d.dot(n), 1.0, ior);
            if rng.next_f64() < f {
                trace_ibl(scene, &Ray::new(above, reflect(d, n)), rng, depth + 1)
            } else {
                m.diffuse * trace_ibl(scene, &Ray::new(below, d), rng, depth + 1)
            }
        }

        Surface::Coated { ior } => {
            // Car paint: a clear coat over colored paint. The coat reflects
            // like glass (Fresnel: little straight on, a lot at grazing
            // angles); the rest of the light reaches the paint (diffuse).
            let f = schlick(-d.dot(n), 1.0, ior);
            let shine = |rng: &mut Rng| trace_ibl(scene, &Ray::new(above, reflect(d, n)), rng, depth + 1);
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

/// A matte surface collects light from its whole hemisphere. Send ONE random
/// direction, picked more often near the normal (cosine-weighted): then the
/// Lambert cosine and 1/PI cancel, and the estimate is simply
/// albedo * (light found that way).
fn diffuse_bounce(scene: &Scene, origin: crate::vec3::Vec3, n: crate::vec3::Vec3, albedo: Color, rng: &mut Rng, depth: u32) -> Color {
    let dir = cosine_direction(n, rng);
    let light = trace_ibl(scene, &Ray::new(origin, dir), rng, depth + 1);
    albedo * limit(light, FIREFLY_CLAMP)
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
        let mut rng = Rng::new(3);
        for _ in 0..200 {
            let c = trace_ibl(&scene, &ray, &mut rng, 0);
            assert!((c.x - 0.5).abs() < 1e-9, "got {c}");
        }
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