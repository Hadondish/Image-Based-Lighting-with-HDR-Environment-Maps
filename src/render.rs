use crate::camera::Camera;
use crate::film::Film;
use crate::ibl::trace_ibl;
use crate::sampling::Rng;
use crate::scene::Scene;
use crate::vec3::Color;
use rayon::prelude::*;

pub fn render(scene: &Scene, camera: &Camera, film: &mut Film, samples: u32) {
    assert!(samples >= 1, "Needs one sample per pixel");
    let (w, h) = (film.width() as f64, film.height() as f64);
    let n = samples as f64;
    let inv_count = 1.0 / (n * n);

    for y in 0..film.height() {
        for x in 0..film.width() {
            let mut sum = Color::new(0.0, 0.0, 0.0);
            for sy in 0..samples {
                for sx in 0..samples {
                    

                    // Offset
                    let ox = (sx as f64 + 0.5) / n;
                    let oy = (sy as f64 + 0.5) / n;
                    let s = (x as f64 + ox) / w;
                    // Film row
                    let t = 1.0 - (y as f64 + oy) / h;
                    sum = sum + scene.trace(&camera.get_ray(s, t));
                }
            }
            film.set_pixel(x, y, sum * inv_count);
        }
    }
}

//  image-based lighting render.
//   - `spp` random paths per pixel (samples per pixel), each through a random
//     spot inside the pixel (jittered), averaged in LINEAR light. Tone mapping
//     happens later, when saving: average first, tone map last.
//   - Every pixel gets its own random numbers (seeded from x and y), so the
//     image is the same on every run.
//   - Rows are rendered in parallel on all CPU cores with rayon.
pub fn render_ibl(scene: &Scene, camera: &Camera, film: &mut Film, spp: u32) {
    render_ibl_seeded(scene, camera, film, spp, 0);
}

// the same, with a `seed` that changes every pixel's random numbers.
// Two renders with different seeds have independent noise; the benchmark
// uses that to make a reference image that doesn't share the test's noise.
// Seed 0 gives exactly the same image as before.
pub fn render_ibl_seeded(scene: &Scene, camera: &Camera, film: &mut Film, spp: u32, seed: u64) {
    assert!(spp >= 1, "Needs one sample per pixel");
    let (width, height) = (film.width(), film.height());
    let (w, h) = (width as f64, height as f64);

    let rows: Vec<Vec<Color>> = (0..height)
        .into_par_iter()
        .map(|y| {
            (0..width)
                .map(|x| {
                    let mut rng = Rng::new((((y as u64) << 32) | x as u64) ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    let mut sum = Color::new(0.0, 0.0, 0.0);
                    for _ in 0..spp {
                        let s = (x as f64 + rng.next_f64()) / w;
                        let t = 1.0 - (y as f64 + rng.next_f64()) / h;
                        sum = sum + trace_ibl(scene, &camera.get_ray(s, t), &mut rng, 0);
                    }
                    sum * (1.0 / spp as f64)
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
    use crate::sphere::Sphere;
    use crate::vec3::Vec3;

    fn red() -> Color {
        Color::new(1.0, 0.0, 0.0)
    }

    fn bg() -> Color {
        Color::new(0.1, 0.1, 0.1)
    }

    fn camera_at(eye: Vec3, aspect: f64) -> Camera {
        Camera::new(eye, Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), 60.0, aspect)
    }

    // lambert shading
    fn scene_with(center: Vec3, radius: f64) -> Scene {
        let mut scene = Scene::new(bg(), Color::new(0.0, 0.0, 0.0));
        scene.add(Sphere::new(center, radius, Material::lambert(red())));
        scene.add_light(PointLight::new(Vec3::new(0.0, 0.0, 50.0), Color::new(1.0, 1.0, 1.0), 1.0));
        scene
    }

    // Check if red
    fn is_red(c: Color) -> bool {
        c.x > 0.3 && c.y < 0.01 && c.z < 0.01
    }

    #[test]
    fn up_is_up_in_image() {
        let scene = scene_with(Vec3::new(0.0, 2.0, 0.0), 0.5);
        let mut film = Film::new(21, 21);
        render(&scene, &camera_at(Vec3::new(0.0, 0.0, 8.0), 1.0), &mut film, 1);
        let top = (0..10).any(|y| (0..21).any(|x| is_red(film.get_pixel(x, y))));
        let bottom = (11..21).any(|y| (0..21).any(|x| is_red(film.get_pixel(x, y))));
        assert!(top && !bottom);
    }

    #[test]
    fn right_is_right_in_image() {
        let scene = scene_with(Vec3::new(2.0, 0.0, 0.0), 0.5);
        let mut film = Film::new(21, 21);
        render(&scene, &camera_at(Vec3::new(0.0, 0.0, 8.0), 1.0), &mut film, 1);
        let left = (0..21).any(|y| (0..10).any(|x| is_red(film.get_pixel(x, y))));
        let right = (0..21).any(|y| (11..21).any(|x| is_red(film.get_pixel(x, y))));
        assert!(right && !left);
    }

    #[test]
    fn wide_film_center_pixel_sees_target() {
        let scene = scene_with(Vec3::new(0.0, 0.0, 0.0), 1.0);
        let mut film = Film::new(16, 8);
        render(&scene, &camera_at(Vec3::new(0.0, 0.0, 5.0), 2.0), &mut film, 1);
        assert!(is_red(film.get_pixel(8, 4)));
        assert_eq!(film.get_pixel(0, 4), bg());
        assert_eq!(film.get_pixel(15, 4), bg());
    }

    #[test]
    fn supersampling_blends_edge_pixels() {
        // Blend
        let scene = scene_with(Vec3::new(0.0, 0.0, 0.0), 1.0);
        let cam = camera_at(Vec3::new(0.0, 0.0, 5.0), 1.0);
        let mut film = Film::new(12, 12);
        render(&scene, &cam, &mut film, 4);
        let blended = (0..12).any(|y| {
            (0..12).any(|x| {
                let c = film.get_pixel(x, y);
                c != bg() && c.y > 0.0 && c.y < 0.1
            })
        });
        assert!(blended);
    }

    #[test]
    fn ibl_render_of_an_empty_scene_is_the_map() {
        // Nothing to hit: every pixel is the environment's light.
        let mut scene = Scene::new(bg(), Color::new(0.0, 0.0, 0.0));
        scene.set_environment(crate::envmap::EnvMap::from_pixels(1, 1, vec![Color::new(3.0, 2.0, 1.0)]));
        let mut film = Film::new(8, 8);
        render_ibl(&scene, &camera_at(Vec3::new(0.0, 0.0, 5.0), 1.0), &mut film, 1);
        assert_eq!(film.get_pixel(4, 4), Color::new(3.0, 2.0, 1.0));
    }
}