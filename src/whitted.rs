// The "before" renderer for the comparison (handout stretch goal): the same
// scene lit the classic way, with point lights instead of the HDR map.
// (Stages 1-3), Whitted 1980.
//
//   matte      -> Blinn-Phong from each point light, hard shadow rays (shade_pixel)
//   mirror     -> tint * (what the reflected ray sees)
//   car paint  -> Fresnel blend of Blinn-Phong paint and the reflected ray
//   glass      -> Fresnel blend of the reflected and the refracted ray
//   miss       -> the flat background color (there is no map)
//
// No random rays: every pixel is the same each run, and there are no soft
// shadows or light bouncing between objects. That is exactly what the
// comparison is meant to show.

use crate::camera::Camera;
use crate::film::Film;
use crate::material::{shade_pixel, Surface};
use crate::optics::{reflect, refract, schlick};
use crate::ray::Ray;
use crate::scene::Scene;
use crate::vec3::Color;
use rayon::prelude::*;

// Most reflection / refraction bounces before giving black.
const WHITTED_DEPTH: u32 = 8;

// Start new rays this far off the surface (no "acne").
const RAY_OFFSET: f64 = 1e-4;

// Color seen along `ray`, lit only by the scene's point lights.
pub fn trace_whitted(scene: &Scene, ray: &Ray, depth: u32) -> Color {
    if depth > WHITTED_DEPTH {
        return Color::new(0.0, 0.0, 0.0);
    }
    let Some(hit) = scene.closest_hit(ray) else {
        return scene.environment(ray.direction()); // the flat background here
    };
    let d = ray.direction().normalize();
    let n = hit.normal;
    let m = hit.material;
    let reflected = || trace_whitted(scene, &Ray::new(hit.point + n * RAY_OFFSET, reflect(d, n)), depth + 1);

    match m.surface {
        Surface::Diffuse => shade_pixel(scene, &hit, ray),
        Surface::Mirror => m.specular * reflected(),
        Surface::Coated { ior } => {
            let f = schlick(-d.dot(n), 1.0, ior);
            shade_pixel(scene, &hit, ray) * (1.0 - f) + reflected() * f
        }
        Surface::Glass { ior } => {
            let (n1, n2) = if hit.front_face { (1.0, ior) } else { (ior, 1.0) };
            let f = schlick(-d.dot(n), n1, n2);
            let transmitted = match refract(d, n, n1 / n2) {
                Some(t) => {
                    let tint = if hit.front_face { m.diffuse } else { Color::new(1.0, 1.0, 1.0) };
                    tint * trace_whitted(scene, &Ray::new(hit.point - n * RAY_OFFSET, t.normalize()), depth + 1)
                }
                None => Color::new(0.0, 0.0, 0.0), // total internal reflection (then f = 1)
            };
            reflected() * f + transmitted * (1.0 - f)
        }
        Surface::ThinGlass { ior } => {
            // A thin sheet: the ray goes straight through.
            let f = schlick(-d.dot(n), 1.0, ior);
            let through = m.diffuse * trace_whitted(scene, &Ray::new(hit.point - n * RAY_OFFSET, d), depth + 1);
            reflected() * f + through * (1.0 - f)
        }
    }
}

/// Render with trace_whitted: `grid` x `grid` evenly spaced rays per pixel
/// (supersampling against jagged edges), rows in parallel with rayon.
pub fn render_whitted(scene: &Scene, camera: &Camera, film: &mut Film, grid: u32) {
    assert!(grid >= 1, "needs at least one ray per pixel");
    let (width, height) = (film.width(), film.height());
    let (w, h, n) = (width as f64, height as f64, grid as f64);
    let rows: Vec<Vec<Color>> = (0..height)
        .into_par_iter()
        .map(|y| {
            (0..width)
                .map(|x| {
                    let mut sum = Color::new(0.0, 0.0, 0.0);
                    for sy in 0..grid {
                        for sx in 0..grid {
                            let s = (x as f64 + (sx as f64 + 0.5) / n) / w;
                            let t = 1.0 - (y as f64 + (sy as f64 + 0.5) / n) / h;
                            sum = sum + trace_whitted(scene, &camera.get_ray(s, t), 0);
                        }
                    }
                    sum * (1.0 / (n * n))
                })
                .collect()
        })
        .collect();
    for (y, row) in rows.into_iter().enumerate() {
        for (x, c) in row.into_iter().enumerate() {
            film.set_pixel(x as u32, y as u32, c);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::light::PointLight;
    use crate::material::Material;
    use crate::plane::Plane;
    use crate::sphere::Sphere;
    use crate::vec3::Vec3;

    fn black() -> Color {
        Color::new(0.0, 0.0, 0.0)
    }

    #[test]
    fn mirror_ball_shows_only_the_flat_sky() {
        // Without a map, a mirror can only reflect the one background color.
        let sky = Color::new(0.5, 0.7, 0.9);
        let mut scene = Scene::new(sky, black());
        scene.add(Sphere::new(Vec3::new(0.0, 0.0, -5.0), 1.0, Material::mirror(Color::new(1.0, 1.0, 1.0))));
        let ray = Ray::new(Vec3::new(0.0, 0.3, 0.0), Vec3::new(0.0, 0.0, -1.0));
        assert_eq!(trace_whitted(&scene, &ray, 0), sky);
    }

    #[test]
    fn point_light_casts_a_hard_shadow() {
        // A ball between the light and the ground: the spot under it gets
        // no light at all (only the ambient term), right next to full light.
        let mut scene = Scene::new(black(), Color::new(0.05, 0.05, 0.05));
        scene.add(Plane::ground(0.0, Material::lambert(Color::new(1.0, 1.0, 1.0))));
        scene.add(Sphere::new(Vec3::new(0.0, 2.0, 0.0), 0.5, Material::lambert(Color::new(1.0, 1.0, 1.0))));
        scene.add_light(PointLight::new(Vec3::new(0.0, 10.0, 0.0), Color::new(1.0, 1.0, 1.0), 1.0));
        let down = |x: f64| Ray::new(Vec3::new(x, 1.0, 0.0), Vec3::new(0.0, -1.0, 0.0));
        let shadow = trace_whitted(&scene, &down(0.0), 0);
        let lit = trace_whitted(&scene, &down(3.0), 0);
        assert!((shadow.x - 0.05).abs() < 1e-9, "shadow {shadow}");
        assert!(lit.x > 0.9, "lit {lit}");
    }
}