mod asphalt;
mod camera;
mod car_scene;
mod envmap;
mod film;
mod ibl;
mod light;
mod mat4;
mod material;
mod obj;
mod optics;
mod plane;
mod polymesh;
mod ray;
mod render;
mod sampling;
mod scene;
mod shape;
mod sphere;
mod texture;
mod tonemap;
mod transform;
mod vec3;
mod whitted;
 
use envmap::EnvMap;
use camera::Camera;
use film::Film;
use light::PointLight;
use material::Material;
use plane::Plane;
use polymesh::{dome, pyramid};
use render::{render, render_ibl};
use scene::Scene;
use sphere::Sphere;
use std::time::Instant;
use texture::Texture;
use tonemap::{stops, ToneOperator};
use transform::Transform;
use vec3::{Color, Vec3};
 
/*
    To run this program and render images:
        cargo run --release
    To render your own Blender/Maya scene from 3 angles instead of the test scene:
        do 'cargo run --release -- path/to/your_scene.obj'

    Make sure files are in the appropirate models folder

    For texture mapping (Earth on a sphere with a starfield):
        cargo run --release -- earth
    (needs textures/earth-map.jpg)

     (needs envmaps/env.hdr):
        cargo run --release -- envtest        environment map background, tone mapped
        cargo run --release -- envtest 1      same, one stop brighter (-1 = darker)
        cargo run --release -- mirror 1       step 3: a chrome ball reflecting the city
        cargo run --release -- glass 1        step 4: a chrome ball and a glass ball
        cargo run --release -- diffuse 1 64   step 5: + matte balls on a matte floor, 64 samples/pixel
        cargo run --release -- testmap        step 6: lookup check, correct and mirrored (bug image)
        cargo run --release -- bvh 1 64       step 7: BVH vs linear search timing, teapot lit by the map
        cargo run --release -- hero 1 16 640  step 8: the Porsche (exposure, samples, width; needs models/car.obj)
        cargo run --release -- hero 1 256 1280 puddles   step 10: the same with rain puddles
        cargo run --release -- hero 1 16 1280 uniform    step 11: without importance sampling (the before image)
        cargo run --release -- compare 1 64 1280         step 12: point lights vs the HDR map
        cargo run --release -- hero 1 256 1920 near      step 13: glass ball near the bumper (or: beside)
        cargo run --release -- bench 1                   step 13: the measurement -> bench.md
*/
 
const WIDTH: u32 = 1024;
const HEIGHT: u32 = 768;
/// 3x3 = 9 rays per pixel for smooth (anti-aliased) edges.
const SAMPLES: u32 = 1;
const ASPECT: f64 = WIDTH as f64 / HEIGHT as f64;
 
fn up() -> Vec3 {
    Vec3::new(0.0, 1.0, 0.0)
}
 
fn grey_floor() -> Plane {
    Plane::ground(0.0, Material::lambert(Color::new(0.75, 0.75, 0.72)))
}
 
fn add_key_and_fill(scene: &mut Scene) {
    scene.add_light(PointLight::new(Vec3::new(-6.0, 9.0, 7.0), Color::new(1.0, 0.95, 0.85), 0.85));
    scene.add_light(PointLight::new(Vec3::new(7.0, 5.0, 5.0), Color::new(0.75, 0.85, 1.0), 0.35));
}
 
// Step 3: hard-coded meshes.
// Left: pyramid (hard edges). Middle: dome with flat normals (faceted).
// Right: the SAME dome with averaged vertex normals (smooth).
fn hardcoded_meshes() -> (Scene, Camera) {
    let mut scene = Scene::new(Color::new(0.62, 0.74, 0.88), Color::new(0.1, 0.1, 0.1));
    scene.add(grey_floor());
    let place = |x: f64, s: f64| Transform::new(Vec3::new(x, 0.0, 0.0), Vec3::new(0.0, 25.0, 0.0), Vec3::new(s, s, s));
    scene.add(pyramid(Material::blinn_phong(Color::new(0.9, 0.65, 0.15), 0.3, 30.0)).with_transform(place(-2.6, 1.0)));
    scene.add(dome(4, 10, false, Material::blinn_phong(Color::new(0.2, 0.45, 0.85), 0.5, 40.0)).with_transform(place(0.0, 1.1)));
    scene.add(dome(4, 10, true, Material::blinn_phong(Color::new(0.2, 0.45, 0.85), 0.5, 40.0)).with_transform(place(2.6, 1.1)));
    add_key_and_fill(&mut scene);
    let cam = Camera::new(Vec3::new(0.0, 4.3, 7.5), Vec3::new(0.0, 0.5, 0.0), up(), 42.0, ASPECT);
    (scene, cam)
}
 
/// Testing public domain obj, use the utah teapot
fn teapot() -> Result<(Scene, Camera), String> {
    let model = obj::load_obj("models/teapot.obj")?;
    println!("  teapot.obj: {} vertices, {} triangles", model.vertices.len(), model.triangle_count());
    let mut scene = Scene::new(Color::new(0.62, 0.74, 0.88), Color::new(0.1, 0.1, 0.1));
    scene.add(grey_floor());
    let mesh = model
        .to_mesh(Material::blinn_phong(Color::new(0.8, 0.15, 0.12), 0.7, 80.0))
        .with_transform(Transform::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, -30.0, 0.0), Vec3::new(0.6, 0.6, 0.6)));
    scene.add(mesh);
    add_key_and_fill(&mut scene);
    let cam = Camera::new(Vec3::new(0.0, 3.9, 6.2), Vec3::new(0.15, 0.7, 0.0), up(), 40.0, ASPECT);
    Ok((scene, cam))
}
 
// Texture mapping : the Earth map on a sphere, against a starfield.
fn earth() -> Result<(Scene, Camera), String> {
    let map = Texture::load("textures/earth-map.jpg")?;
    let ambient = 0.03; // very dim, so the night side of the Earth is dark
    let mut scene = Scene::new(Color::new(0.0, 0.0, 0.0), Color::new(ambient, ambient, ambient));

    // The Earth: radius 2 at the origin. Diffuse is WHITE so the picture's own
    // colors show; a little specular gives the oceans a sun glint.
    // Spin 75 degrees about Y so the Americas face the camera,
    // then tilt 20 degrees about Z like the real axis.
    let earth = Sphere::new(Vec3::new(0.0, 0.0, 0.0), 2.0, Material::blinn_phong(Color::new(1.0, 1.0, 1.0), 0.25, 40.0))
        .with_texture(map)
        .with_rotation(Vec3::new(0.0, 75.0, 20.0));
    scene.add(earth);

    // Starfield: 400 small spheres far behind the Earth.
    // Stars  get ambient light in our shader, so their diffuse is set to the 
    // brightness / ambient, (ambient * diffuse = brightness).
    let mut seed: u64 = 116;
    let mut random = move || {
        // Same stars every run.
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    for _ in 0..400 {
        let x = -45.0 + 90.0 * random();
        let y = -32.0 + 64.0 * random();
        let z = -70.0 - 20.0 * random();
        let radius = 0.05 + 0.09 * random();
        let b = (0.5 + 0.5 * random()) / ambient;
        scene.add(Sphere::new(Vec3::new(x, y, z), radius, Material::lambert(Color::new(b, b, b * 0.95))));
    }

    // The Sun: one bright point light, front-left.
    scene.add_light(PointLight::new(Vec3::new(-30.0, 10.0, 45.0), Color::new(1.0, 0.98, 0.94), 1.2));

    let cam = Camera::new(Vec3::new(0.0, 1.0, 7.5), Vec3::new(0.0, 0.0, 0.0), up(), 40.0, ASPECT);
    Ok((scene, cam))
}

// Material for each object in the vase scene, picked by the object's name.
fn scene_material(name: &str) -> Material {
    let name = name.to_lowercase();
    if name.contains("vase") {
        Material::blinn_phong(Color::new(0.16, 0.45, 0.70), 0.8, 120.0) // glazed ceramic
    } else if name.contains("table") {
        Material::blinn_phong(Color::new(0.45, 0.26, 0.13), 0.15, 20.0) // wood
    } else {
        Material::lambert(Color::new(0.85, 0.84, 0.82)) // backdrop / anything else
    }
}
 
// Step 5: vase, table and backdrop from an .obj, lit by 3 lights.
fn vase_scene(path: &str) -> Result<Scene, String> {
    let model = obj::load_obj(path)?;
    println!("  {path}: {} vertices, {} triangles", model.vertices.len(), model.triangle_count());
    let mut scene = Scene::new(Color::new(0.05, 0.05, 0.06), Color::new(0.08, 0.08, 0.08));
    for (name, mesh) in model.to_meshes(scene_material) {
        println!("    object '{name}': {} triangles", mesh.triangle_count());
        scene.add(mesh);
    }
    // Key: warm, front-left, high. Fill: cool, front-right, low. Rim: behind-right.
    scene.add_light(PointLight::new(Vec3::new(-2.5, 3.5, 3.0), Color::new(1.0, 0.93, 0.82), 0.8));
    scene.add_light(PointLight::new(Vec3::new(3.0, 1.8, 2.5), Color::new(0.7, 0.8, 1.0), 0.3));
    scene.add_light(PointLight::new(Vec3::new(1.5, 3.0, -1.0), Color::new(1.0, 1.0, 1.0), 0.35));
    Ok(scene)
}
 
fn vase_cameras() -> [(&'static str, Camera); 3] {
    let target = Vec3::new(0.0, 0.9, 0.0);
    [
        ("5_scene_front.png", Camera::new(Vec3::new(0.0, 1.35, 3.4), target, up(), 40.0, ASPECT)),
        ("6_scene_high_left.png", Camera::new(Vec3::new(-2.6, 2.3, 2.2), target, up(), 40.0, ASPECT)),
        ("7_scene_low_close_up.png", Camera::new(Vec3::new(1.1, 1.0, 1.3), Vec3::new(0.0, 1.0, 0.0), up(), 40.0, ASPECT)),
    ]
}
 
fn save(name: &str, scene: &Scene, camera: &Camera) {
    let start = Instant::now();
    let mut film = Film::new(WIDTH, HEIGHT);
    render(scene, camera, &mut film, SAMPLES);
    film.save_png(name).expect("failed to write image");
    println!("Wrote {name} in {:.1}s", start.elapsed().as_secs_f64());
}

/// Like save, but tone maps HDR light (exposure in stops, Reinhard, gamma).
fn save_tonemapped(name: &str, scene: &Scene, camera: &Camera, exposure_stops: f64) {
    let start = Instant::now();
    let mut film = Film::new(WIDTH, HEIGHT);
    render(scene, camera, &mut film, SAMPLES);
    film.save_tonemapped(name, stops(exposure_stops), ToneOperator::Reinhard)
        .expect("failed to write image");
    println!("Wrote {name} in {:.1}s (exposure {exposure_stops:+} stops)", start.elapsed().as_secs_f64());
}
 
/// Image-based lighting render (ibl.rs), tone mapped. Samples per pixel
/// come from the 3rd command-line argument (default 16).
fn save_ibl(name: &str, scene: &Scene, camera: &Camera, exposure_stops: f64) {
    let spp: u32 = std::env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(16);
    let start = Instant::now();
    let mut film = Film::new(WIDTH, HEIGHT);
    render_ibl(scene, camera, &mut film, spp);
    film.save_tonemapped(name, stops(exposure_stops), ToneOperator::Reinhard)
        .expect("failed to write image");
    println!("Wrote {name} in {:.1}s (exposure {exposure_stops:+} stops, {spp} samples/pixel)", start.elapsed().as_secs_f64());
}

/// The Shanghai map, turned so the skyline is straight ahead.
fn shanghai() -> Result<EnvMap, String> {
    let mut env = EnvMap::load("envmaps/env.hdr")?;
    env.rotation_deg = 90.0;
    Ok(env)
}

fn main() {
    let scene_path = std::env::args().nth(1);
    // Optional exposure in stops as the 2nd argument, e.g. `mirror 1`.
    let exposure: f64 = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(0.0);

    // Final project, step 3: a chrome ball lit only by the environment map.
    if scene_path.as_deref() == Some("mirror") {
        let mut scene = Scene::new(Color::new(0.0, 0.0, 0.0), Color::new(0.0, 0.0, 0.0));
        match shanghai() {
            Ok(env) => scene.set_environment(env),
            Err(e) => {
                eprintln!("{e}");
                return;
            }
        }
        scene.add(Sphere::new(Vec3::new(0.0, 1.0, 0.0), 1.0, Material::mirror(Color::new(0.9, 0.9, 0.9))));
        let cam = Camera::new(Vec3::new(0.0, 1.0, 4.0), Vec3::new(0.0, 1.0, 0.0), up(), 50.0, ASPECT);
        save_ibl("mirror.png", &scene, &cam, exposure);
        return;
    }

    // Final project, step 4: chrome on the left, glass on the right.
    if scene_path.as_deref() == Some("glass") {
        let mut scene = Scene::new(Color::new(0.0, 0.0, 0.0), Color::new(0.0, 0.0, 0.0));
        match shanghai() {
            Ok(env) => scene.set_environment(env),
            Err(e) => {
                eprintln!("{e}");
                return;
            }
        }
        scene.add(Sphere::new(Vec3::new(-1.2, 1.0, 0.0), 1.0, Material::mirror(Color::new(0.9, 0.9, 0.9))));
        scene.add(Sphere::new(Vec3::new(1.2, 1.0, 0.0), 1.0, Material::glass(1.5, Color::new(1.0, 1.0, 1.0))));
        let cam = Camera::new(Vec3::new(0.0, 1.0, 5.0), Vec3::new(0.0, 1.0, 0.0), up(), 50.0, ASPECT);
        save_ibl("glass.png", &scene, &cam, exposure);
        return;
    }

    // Final project, step 13: the measurement (noise and time, uniform vs
    // importance sampling), written to bench.md.
    if scene_path.as_deref() == Some("bench") {
        if let Err(e) = shanghai().and_then(|env| car_scene::bench(env, exposure)) {
            eprintln!("{e}");
        }
        return;
    }

    // Final project, step 12: point lights vs the HDR map, same scene and camera.
    if scene_path.as_deref() == Some("compare") {
        let spp: u32 = std::env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(64);
        let width: u32 = std::env::args().nth(4).and_then(|s| s.parse().ok()).unwrap_or(1280);
        let puddles = std::env::args().skip(5).any(|w| w == "puddles");
        let result = shanghai().and_then(|env| car_scene::compare(env, exposure, spp, width, puddles));
        if let Err(e) = result {
            eprintln!("{e}");
        }
        return;
    }

    // Final project, step 8: the Porsche hero image (car_scene.rs).
    if scene_path.as_deref() == Some("hero") {
        let spp: u32 = std::env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(16);
        let width: u32 = std::env::args().nth(4).and_then(|s| s.parse().ok()).unwrap_or(1920);
        // Optional words after the width, in any order: puddles, uniform,
        // and near or beside (where the glass ball goes; default in front).
        let words: Vec<String> = std::env::args().skip(5).collect();
        let has = |word: &str| words.iter().any(|w| w == word);
        let puddles = has("puddles");
        let importance = !has("uniform");
        let ball = if has("near") {
            car_scene::BallPlace::Near
        } else if has("beside") {
            car_scene::BallPlace::Beside
        } else {
            car_scene::BallPlace::Front
        };
        let result = shanghai().and_then(|env| car_scene::hero(env, exposure, spp, width, puddles, importance, ball));
        if let Err(e) = result {
            eprintln!("{e}");
        }
        return;
    }

    // Final project, step 7: the BVH. Times the same small render with the
    // BVH and with Stage 3's linear search, then saves a full image.
    if scene_path.as_deref() == Some("bvh") {
        let model = match obj::load_obj("models/teapot.obj") {
            Ok(m) => m,
            Err(e) => {
                eprintln!("{e}");
                return;
            }
        };
        let env = match shanghai() {
            Ok(env) => env,
            Err(e) => {
                eprintln!("{e}");
                return;
            }
        };
        let teapot = model
            .to_mesh(Material::lambert(Color::new(0.8, 0.8, 0.8)))
            .with_transform(Transform::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, -30.0, 0.0), Vec3::new(0.6, 0.6, 0.6)));
        println!("  teapot: {} triangles, {} BVH nodes", teapot.triangle_count(), teapot.bvh_node_count());
        let cam = Camera::new(Vec3::new(0.0, 2.6, 5.0), Vec3::new(0.15, 0.7, 0.0), up(), 40.0, ASPECT);

        let scene_with = |use_bvh: bool| {
            let mut mesh = teapot.clone();
            mesh.use_bvh = use_bvh;
            let mut scene = Scene::new(Color::new(0.0, 0.0, 0.0), Color::new(0.0, 0.0, 0.0));
            scene.set_environment(env.clone());
            scene.add(Plane::ground(0.0, Material::lambert(Color::new(0.5, 0.5, 0.5))));
            scene.add(mesh);
            scene
        };

        // Timing: a small 256 x 192 render, 4 samples per pixel, both ways.
        let mut times = Vec::new();
        for (use_bvh, label) in [(true, "BVH"), (false, "linear search")] {
            let start = Instant::now();
            let mut film = Film::new(256, 192);
            render_ibl(&scene_with(use_bvh), &cam, &mut film, 4);
            let secs = start.elapsed().as_secs_f64();
            println!("  {label}: {secs:.2}s");
            times.push(secs);
        }
        println!("  BVH speed-up: {:.0}x", times[1] / times[0]);

        save_ibl("bvh_teapot.png", &scene_with(true), &cam, exposure);
        return;
    }

    // Final project, step 6: the test map (IBL lecture slide 19). Camera looks
    // straight ahead (-Z): green must fill the middle, red must be on the RIGHT.
    // The second image makes the mirrored-lookup mistake on purpose.
    if scene_path.as_deref() == Some("testmap") {
        for (mirrored, name) in [(false, "testmap_correct.png"), (true, "bug_mirrored.png")] {
            let mut env = EnvMap::test_grid(1024, 512);
            env.mirrored = mirrored;
            let mut scene = Scene::new(Color::new(0.0, 0.0, 0.0), Color::new(0.0, 0.0, 0.0));
            scene.set_environment(env);
            scene.add(Plane::ground(0.0, Material::lambert(Color::new(0.5, 0.5, 0.5))));
            scene.add(Sphere::new(Vec3::new(-0.9, 0.8, 0.0), 0.8, Material::mirror(Color::new(0.9, 0.9, 0.9))));
            scene.add(Sphere::new(Vec3::new(0.9, 0.8, 0.0), 0.8, Material::glass(1.5, Color::new(1.0, 1.0, 1.0))));
            let cam = Camera::new(Vec3::new(0.0, 1.0, 4.0), Vec3::new(0.0, 0.9, -2.0), up(), 70.0, ASPECT);
            save_ibl(name, &scene, &cam, exposure);
        }
        return;
    }

    // Final project, step 5: matte surfaces lit by the whole environment.
    // A matte floor, a white matte ball and a red matte ball, with the chrome
    // and glass balls from steps 3-4. No lights: the HDR map is the only light.
    if scene_path.as_deref() == Some("diffuse") {
        let mut scene = Scene::new(Color::new(0.0, 0.0, 0.0), Color::new(0.0, 0.0, 0.0));
        match shanghai() {
            Ok(env) => scene.set_environment(env),
            Err(e) => {
                eprintln!("{e}");
                return;
            }
        }
        scene.add(Plane::ground(0.0, Material::lambert(Color::new(0.5, 0.5, 0.5))));
        scene.add(Sphere::new(Vec3::new(-2.2, 0.8, 0.0), 0.8, Material::mirror(Color::new(0.9, 0.9, 0.9))));
        scene.add(Sphere::new(Vec3::new(-0.4, 0.8, 0.5), 0.8, Material::lambert(Color::new(0.8, 0.8, 0.8))));
        scene.add(Sphere::new(Vec3::new(1.4, 0.8, 0.0), 0.8, Material::lambert(Color::new(0.75, 0.1, 0.08))));
        scene.add(Sphere::new(Vec3::new(3.0, 0.8, 0.9), 0.8, Material::glass(1.5, Color::new(1.0, 1.0, 1.0))));
        let cam = Camera::new(Vec3::new(0.3, 2.0, 7.0), Vec3::new(0.3, 0.7, 0.0), up(), 45.0, ASPECT);
        save_ibl("diffuse.png", &scene, &cam, exposure);
        return;
    }

    // Final project, steps 1-2: the environment map as the background, tone mapped.
    if scene_path.as_deref() == Some("envtest") {
        let mut scene = Scene::new(Color::new(0.0, 0.0, 0.0), Color::new(0.1, 0.1, 0.1));
        match EnvMap::load("envmaps/env.hdr") {
            Ok(mut env) => {
                env.rotation_deg = 90.0; // the skyline straight ahead
                scene.set_environment(env);
            }
            Err(e) => {
                eprintln!("{e}");
                return;
            }
        }
        let cam = Camera::new(Vec3::new(0.0, 1.0, 5.0), Vec3::new(0.0, 1.0, 0.0), up(), 60.0, ASPECT);
        save_tonemapped("envtest.png", &scene, &cam, exposure);
        return;
    }

    // Texture mapping assignment: cargo run --release -- earth
    if scene_path.as_deref() == Some("earth") {
        match earth() {
            Ok((scene, cam)) => save("earth.png", &scene, &cam),
            Err(e) => eprintln!("skipping earth: {e}"),
        }
        return;
    }
 
    if scene_path.is_none() {
        let (scene, cam) = hardcoded_meshes();
        save("1_hardcoded_meshes.png", &scene, &cam);
 
        match teapot() {
            Ok((scene, cam)) => save("2_teapot.png", &scene, &cam),
            Err(e) => eprintln!("skipping teapot: {e}"),
        }
    }
 
    let path = scene_path.unwrap_or_else(|| "models/my_scene.obj".to_string());
    match vase_scene(&path) {
        Ok(scene) => {
            for (name, cam) in vase_cameras() {
                save(name, &scene, &cam);
            }
        }
        Err(e) => eprintln!("skipping vase scene: {e}"),
    }
}