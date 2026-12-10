// Image-based lighting: color a ray using only the environment map.
// (IBL lecture slide 17; Debevec 1998.)
//
// Every ray either hits something or escapes:
//   miss    -> environment(d): the light from the photograph in that direction
//   mirror  -> tint * (what the reflected ray sees)
//   other   -> for now, the old point-light shading (step 5 replaces this
//              with light gathered from the whole environment)

use crate::material::{shade_pixel, Surface};
use crate::optics::reflect;
use crate::ray::Ray;
use crate::scene::Scene;
use crate::vec3::Color;

/// Most bounces a ray may take (two mirrors facing each other would
/// otherwise bounce forever). Past this, the ray gives black.
const MAX_DEPTH: u32 = 8;

/// Start new rays this far off the surface, so a reflected ray can't hit
/// the surface it starts on (the epsilon fix for "acne").
const RAY_OFFSET: f64 = 1e-4;

/// What light comes back along `ray`?
pub fn trace_ibl(scene: &Scene, ray: &Ray, depth: u32) -> Color {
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

    match m.surface {
        Surface::Mirror => {
            // Bounce off at the same angle and see what the new ray sees.
            let bounced = Ray::new(hit.point + n * RAY_OFFSET, reflect(d, n));
            m.specular * trace_ibl(scene, &bounced, depth + 1)
        }
        Surface::Diffuse => shade_pixel(scene, &hit, ray),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envmap::EnvMap;
    use crate::material::Material;
    use crate::sphere::Sphere;
    use crate::vec3::Vec3;

    fn black() -> Color {
        Color::new(0.0, 0.0, 0.0)
    }

    #[test]
    fn miss_returns_the_map() {
        let mut scene = Scene::new(black(), black());
        scene.set_environment(EnvMap::from_pixels(1, 1, vec![Color::new(3.0, 2.0, 1.0)]));
        let ray = Ray::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -1.0));
        assert_eq!(trace_ibl(&scene, &ray, 0), Color::new(3.0, 2.0, 1.0));
    }

    #[test]
    fn mirror_reflects_the_map_times_its_tint() {
        // Sky of 2.0 everywhere, mirror reflecting 90%: we see 1.8.
        let mut scene = Scene::new(black(), black());
        scene.set_environment(EnvMap::from_pixels(1, 1, vec![Color::new(2.0, 2.0, 2.0)]));
        scene.add(Sphere::new(Vec3::new(0.0, 0.0, -5.0), 1.0, Material::mirror(Color::new(0.9, 0.9, 0.9))));
        let ray = Ray::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -1.0));
        let c = trace_ibl(&scene, &ray, 0);
        assert!((c.x - 1.8).abs() < 1e-9);
    }

    #[test]
    fn two_facing_mirrors_stop_after_max_depth() {
        // A ray trapped between two mirrors ends instead of running forever.
        let mut scene = Scene::new(black(), black());
        scene.set_environment(EnvMap::from_pixels(1, 1, vec![Color::new(1.0, 1.0, 1.0)]));
        let chrome = Material::mirror(Color::new(1.0, 1.0, 1.0));
        scene.add(Sphere::new(Vec3::new(0.0, 0.0, -3.0), 1.0, chrome));
        scene.add(Sphere::new(Vec3::new(0.0, 0.0, 3.0), 1.0, chrome));
        let ray = Ray::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -1.0));
        assert_eq!(trace_ibl(&scene, &ray, 0), black());
    }
}