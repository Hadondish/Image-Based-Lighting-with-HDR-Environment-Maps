// the Porsche on the ground beside a glass ball and a
// chrome ball, lit only by the HDR environment map (Project G hero image).
//
//   cargo run --release -- hero EXPOSURE SAMPLES [WIDTH] [puddles] [uniform] [near|beside]
//   e.g. cargo run --release -- hero 1 16 640     quick preview, 640 x 360
//        cargo run --release -- hero 1 1024       final, 1920 x 1080
//        cargo run --release -- hero 1 256 1280 puddles   wet ground -> hero_puddles.png
//        cargo run --release -- hero 1 16 1280 uniform    no importance sampling -> hero_uniform.png
//        cargo run --release -- hero 1 256 1920 near       glass ball just off the bumper -> hero_near.png
//        cargo run --release -- bench 1                    the measurement -> bench.md
//
// The car is models/car.obj (converted from the Sketchfab glTF by
// tools/gltf_to_obj.py). Its parts keep their own materials: each material
// name starts with a category (paint_, glass_, chrome_, tire_, gloss_,
// matte_) that car_material turns into a surface.

use crate::camera::Camera;
use crate::envmap::EnvMap;
use crate::film::Film;
use crate::light::PointLight;
use crate::material::Material;
use crate::obj;
use crate::asphalt::AsphaltGround;
use crate::polymesh::PolyMesh;
use crate::render::{render_ibl, render_ibl_seeded};
use crate::tonemap::tone_map;
use crate::whitted::render_whitted;
use crate::scene::Scene;
use crate::sphere::Sphere;
use crate::tonemap::{stops, ToneOperator};
use crate::vec3::{Color, Vec3};
use std::time::Instant;

/// The car is scaled so it is this many units (meters) long; a 911 is ~4.5 m.
const CAR_LENGTH: f64 = 4.5;

/// Pick a surface for one part of the car from its material name and its
/// .mtl color (kd). Names written by tools/gltf_to_obj.py start with a category.
pub fn car_material(name: &str, kd: Option<Color>) -> Material {
    let kd = kd.unwrap_or(Color::new(0.5, 0.5, 0.5));
    let dark = Color::new(kd.x.min(0.9), kd.y.min(0.9), kd.z.min(0.9)); // albedo below 1
    let category = name.to_lowercase();
    let category = category.split('_').next().unwrap_or("");
    match category {
        "glass" => glass_for(kd),
        "chrome" => Material::mirror(Color::new(0.85, 0.85, 0.85)),
        "tire" => Material::lambert(Color::new(0.03, 0.03, 0.03)),
        "paint" => Material::car_paint(kd),
        "gloss" => Material::car_paint(dark), // clear-coated trim, glossy black plastic
        _ => Material::lambert(dark),         // "matte": interior, rough parts
    }
}

/// Car glass: clear, unless its color is clearly tinted (red taillights).
fn glass_for(kd: Color) -> Material {
    let biggest = kd.x.max(kd.y).max(kd.z);
    let smallest = kd.x.min(kd.y).min(kd.z);
    let tint = if biggest > 0.2 && biggest > 2.0 * smallest + 0.1 {
        let k = kd * (1.0 / biggest);
        Color::new(0.1 + 0.85 * k.x, 0.1 + 0.85 * k.y, 0.1 + 0.85 * k.z)
    } else {
        Color::new(0.85, 0.88, 0.88)
    };
    Material::thin_glass(1.5, tint)
}

/// Load the car, turn it so its length runs along X, scale it to CAR_LENGTH,
/// center it, and stand its wheels on y = 0. One mesh, one BVH, a material
/// per triangle.
pub fn load_car(path: &str) -> Result<PolyMesh, String> {
    let start = Instant::now();
    let mut model = obj::load_obj(path)?;

    // Bounding box of the whole model, to size and place it.
    let inf = f64::INFINITY;
    let (mut lo, mut hi) = (Vec3::new(inf, inf, inf), Vec3::new(-inf, -inf, -inf));
    for p in &model.vertices {
        lo = Vec3::new(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z));
        hi = Vec3::new(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z));
    }
    let ext = hi - lo;
    // Long side along Z? Turn it a quarter so it runs along X.
    let turn: f64 = if ext.z > ext.x { 90.0 } else { 0.0 };
    let s = CAR_LENGTH / ext.x.max(ext.z);
    let center = Vec3::new((lo.x + hi.x) / 2.0, lo.y, (lo.z + hi.z) / 2.0);
    let (sin, cos) = turn.to_radians().sin_cos();
    let spin = |v: Vec3| Vec3::new(v.x * cos + v.z * sin, v.y, -v.x * sin + v.z * cos);
    for p in model.vertices.iter_mut() {
        *p = spin((*p - center) * s);
    }
    for n in model.normals.iter_mut() {
        *n = spin(*n);
    }

    let mesh = model.to_single_mesh(car_material);
    println!(
        "  {path}: {} triangles, {} BVH nodes (loaded in {:.1}s)",
        mesh.triangle_count(),
        mesh.bvh_node_count(),
        start.elapsed().as_secs_f64()
    );
    for (name, count) in model.material_names() {
        let kind = car_material(&name, model.mtl_colors.get(&name).copied()).surface;
        println!("    {name:<40} {count:>8} triangles -> {kind:?}");
    }
    Ok(mesh)
}

/// Front three-quarter view, low, with the glass ball in front of the nose.
pub fn hero_camera(aspect: f64) -> Camera {
    Camera::new(Vec3::new(6.9, 1.0, 5.6), Vec3::new(0.3, 0.6, -0.4), Vec3::new(0.0, 1.0, 0.0), 36.0, aspect)
}

/// The hero scene: ground (with or without puddles), glass ball, chrome ball, car, lit by `env`.
pub fn hero_scene(car: PolyMesh, env: EnvMap, puddles: bool, ball: BallPlace) -> Scene {
    let mut scene = Scene::new(Color::new(0.0, 0.0, 0.0), Color::new(0.0, 0.0, 0.0));
    scene.set_environment(env);
    scene.add(AsphaltGround::new(0.0, true, puddles)); // procedural asphalt with parking lines, optionally wet (asphalt.rs)
    add_balls(&mut scene, ball);
    scene.add(car);
    scene
}

/// Where the glass ball sits (step 13). A glass ball shows what is BEHIND it,
/// upside down, so it has to be between the camera and the car to show the car.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BallPlace {
    /// In front of the car: large, the car clearly upside down inside it.
    Front,
    /// Just off the front bumper, a bit smaller: the car's front inside it.
    Near,
    /// Beside the car: the whole car visible, the ball shows the city.
    Beside,
}

impl BallPlace {
    /// (center, radius) of the glass ball, resting on the ground (y = radius).
    fn sphere(self) -> (Vec3, f64) {
        match self {
            BallPlace::Front => (Vec3::new(4.45, 0.55, 2.35), 0.55),
            BallPlace::Near => (Vec3::new(3.3, 0.45, 1.5), 0.45),
            BallPlace::Beside => (Vec3::new(3.0, 0.5, -2.1), 0.5),
        }
    }

    /// Added to the file name, so the three versions don't overwrite each other.
    fn suffix(self) -> &'static str {
        match self {
            BallPlace::Front => "",
            BallPlace::Near => "_near",
            BallPlace::Beside => "_beside",
        }
    }
}

/// The glass ball (at `ball`) and the chrome ball behind the car.
fn add_balls(scene: &mut Scene, ball: BallPlace) {
    let (center, radius) = ball.sphere();
    scene.add(Sphere::new(center, radius, Material::glass(1.5, Color::new(0.97, 0.98, 0.98))));
    scene.add(Sphere::new(Vec3::new(-3.6, 0.42, 0.9), 0.42, Material::mirror(Color::new(0.9, 0.9, 0.9))));
}

/// Render the hero image: `cargo run --release -- hero EXPOSURE SAMPLES [WIDTH] [puddles] [uniform]`.
/// The file name says which options were on (hero.png, hero_puddles.png,
/// hero_uniform.png, hero_puddles_uniform.png), so versions can be compared.
/// `uniform` turns importance sampling off (step 5's plain random bounces):
/// the "before" image for the before/after pair.
pub fn hero(env: EnvMap, exposure_stops: f64, spp: u32, width: u32, puddles: bool, importance: bool, ball: BallPlace) -> Result<(), String> {
    let out = format!(
        "hero{}{}{}.png",
        ball.suffix(),
        if puddles { "_puddles" } else { "" },
        if importance { "" } else { "_uniform" }
    );
    let height = width * 9 / 16;
    let car = load_car("models/car.obj")?;
    let mut scene = hero_scene(car, env, puddles, ball);
    scene.importance_sampling = importance;
    let cam = hero_camera(width as f64 / height as f64);
    let start = Instant::now();
    let mut film = Film::new(width, height);
    render_ibl(&scene, &cam, &mut film, spp);
    film.save_tonemapped(&out, stops(exposure_stops), ToneOperator::Reinhard)
        .map_err(|e| e.to_string())?;
    println!(
        "Wrote {out}: {width} x {height}, {spp} samples/pixel, {:.1}s",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Step 12, the point-light comparison (handout stretch goal):
///   compare_pointlights.png  the same car, balls, ground and camera, lit the
///                            classic way: two point lights, Blinn-Phong,
///                            hard shadows, a flat sky color (whitted.rs)
///   compare_ibl.png          lit only by the HDR map (path tracing + MIS)
/// `cargo run --release -- compare EXPOSURE SAMPLES [WIDTH] [puddles]`
pub fn compare(env: EnvMap, exposure_stops: f64, spp: u32, width: u32, puddles: bool) -> Result<(), String> {
    let height = width * 9 / 16;
    let cam = hero_camera(width as f64 / height as f64);

    // Before: point lights. A warm "key" light high on the left, a weak cool
    // "fill" light on the right, a flat blue-grey sky, a little ambient.
    let mut before = Scene::new(Color::new(0.55, 0.7, 0.9), Color::new(0.12, 0.12, 0.12));
    before.add(AsphaltGround::new(0.0, true, puddles));
    add_balls(&mut before, BallPlace::Front);
    before.add(load_car("models/car.obj")?);
    before.add_light(PointLight::new(Vec3::new(-20.0, 30.0, 25.0), Color::new(1.0, 0.97, 0.9), 0.85));
    before.add_light(PointLight::new(Vec3::new(25.0, 12.0, 10.0), Color::new(0.8, 0.85, 1.0), 0.3));
    let start = Instant::now();
    let mut film = Film::new(width, height);
    render_whitted(&before, &cam, &mut film, 2); // 2 x 2 rays per pixel
    // Saved the way Stages 1-3 saved: values above 1 clipped, no tone curve.
    film.save_png("compare_pointlights.png").map_err(|e| e.to_string())?;
    println!("Wrote compare_pointlights.png: {width} x {height}, {:.1}s", start.elapsed().as_secs_f64());
    drop(before);

    // After: the HDR map only (the hero scene, no point lights).
    let scene = hero_scene(load_car("models/car.obj")?, env, puddles, BallPlace::Front);
    let start = Instant::now();
    let mut film = Film::new(width, height);
    render_ibl(&scene, &cam, &mut film, spp);
    film.save_tonemapped("compare_ibl.png", stops(exposure_stops), ToneOperator::Reinhard)
        .map_err(|e| e.to_string())?;
    println!("Wrote compare_ibl.png: {width} x {height}, {spp} samples/pixel, {:.1}s", start.elapsed().as_secs_f64());
    Ok(())
}

/// Step 13, the required measurement: how much does importance sampling
/// reduce the noise, and what does it cost?
///
/// Renders the hero view small (320 x 180) once at 1024 samples per pixel
/// with a different seed (the reference: as close to the true image as we
/// can get), then at 4, 16 and 64 spp with and without importance sampling.
/// The error is the RMS difference from the reference, per pixel and color
/// channel, after tone mapping (0..1, what you see on screen). Writes the
/// table, with the conditions, to bench.md.
/// `cargo run --release -- bench EXPOSURE`
pub fn bench(env: EnvMap, exposure_stops: f64) -> Result<(), String> {
    let (w, h) = (320u32, 180u32);
    let cam = hero_camera(w as f64 / h as f64);
    let mut scene = hero_scene(load_car("models/car.obj")?, env, false, BallPlace::Front);
    let exposure = stops(exposure_stops);

    let start = Instant::now();
    let mut reference = Film::new(w, h);
    scene.importance_sampling = true;
    render_ibl_seeded(&scene, &cam, &mut reference, 1024, 99);
    println!("  reference (1024 spp): {:.1}s", start.elapsed().as_secs_f64());

    let mut lines = vec![
        "# Measurement: noise with and without importance sampling".to_string(),
        String::new(),
        format!(
            "Hero view, {w} x {h} pixels, Shanghai Bund 4K HDR, exposure {exposure_stops:+} stops, Reinhard, \
             {} CPU threads (rayon), release build.",
            rayon::current_num_threads()
        ),
        "Error = RMS difference from a 1024-spp reference (other random seed), per pixel and channel, after tone mapping (0..1).".to_string(),
        String::new(),
        "| spp | uniform: error | uniform: time (s) | importance sampling: error | importance sampling: time (s) |".to_string(),
        "|---|---|---|---|---|".to_string(),
    ];
    for spp in [4, 16, 64] {
        let mut cells = Vec::new();
        for importance in [false, true] {
            scene.importance_sampling = importance;
            let start = Instant::now();
            let mut film = Film::new(w, h);
            render_ibl(&scene, &cam, &mut film, spp);
            let secs = start.elapsed().as_secs_f64();
            let err = rms_error(&film, &reference, exposure);
            println!("  {spp:>3} spp, {}: error {err:.4}, {secs:.2}s", if importance { "importance" } else { "uniform   " });
            cells.push(format!("{err:.4} | {secs:.2}"));
        }
        lines.push(format!("| {spp} | {} | {} |", cells[0], cells[1]));
    }
    lines.push(String::new());
    lines.push("Each 4x more samples should roughly halve the error (Monte Carlo error falls as 1/sqrt(spp)).".to_string());
    lines.push("Uniform sampling also loses light to the firefly clamp, so its error stops falling: that part is bias, not noise.".to_string());

    let text = lines.join("\n") + "\n";
    std::fs::write("bench.md", &text).map_err(|e| e.to_string())?;
    println!("\n{text}Wrote bench.md");
    Ok(())
}

/// RMS difference between two films after tone mapping, per pixel and channel.
fn rms_error(a: &Film, b: &Film, exposure: f64) -> f64 {
    let mut sum = 0.0;
    for y in 0..a.height() {
        for x in 0..a.width() {
            let p = tone_map(a.get_pixel(x, y), exposure, ToneOperator::Reinhard);
            let q = tone_map(b.get_pixel(x, y), exposure, ToneOperator::Reinhard);
            let d = p - q;
            sum += d.x * d.x + d.y * d.y + d.z * d.z;
        }
    }
    (sum / (3.0 * a.width() as f64 * a.height() as f64)).sqrt()
}