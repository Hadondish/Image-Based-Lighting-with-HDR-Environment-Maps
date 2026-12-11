use crate::envmap::EnvMap;
use crate::light::PointLight;
use crate::material::shade_pixel;
use crate::ray::Ray;
use crate::shape::{Hit, Shape};
use crate::vec3::{Color, Vec3};

pub const T_MIN: f64 = 1e-6;


pub struct Scene {
    pub objects: Vec<Box<dyn Shape>>,
    pub lights: Vec<PointLight>,
    pub background: Color,

    pub ambient: Color, // Ambient Color

    // the HDR photograph of the light (None = flat background)
    pub env: Option<EnvMap>,

    // Step 11: aim rays at the bright parts of the map (true), or only use
    // random cosine-weighted bounces like step 5 (false, the "before" image).
    pub importance_sampling: bool,
}

impl Scene {
    pub fn new(background: Color, ambient: Color) -> Self {
        Self {
            objects: Vec::new(),
            lights: Vec::new(),
            background,
            ambient,
            env: None,
            importance_sampling: true,
        }
    }

    pub fn add<S: Shape + 'static>(&mut self, shape: S) {
        self.objects.push(Box::new(shape));
    }

    pub fn add_light(&mut self, light: PointLight) {
        self.lights.push(light);
    }

    pub fn set_environment(&mut self, env: EnvMap) {
        self.env = Some(env);
    }

    // Light arriving from direction d when a ray escapes the scene:
    // the environment map if there is one, otherwise the flat background.
    pub fn environment(&self, d: Vec3) -> Color {
        match &self.env {
            Some(env) => env.environment(d),
            None => self.background,
        }
    }

    pub fn closest_hit(&self, ray: &Ray) -> Option<Hit> {
        let mut closest = None;
        let mut t_max = f64::INFINITY;
        for obj in &self.objects {
            if let Some(hit) = obj.hit(ray, T_MIN, t_max) {
                t_max = hit.t;
                closest = Some(hit);
            }
        }

        closest
    }

    pub fn in_shadow(&self, point: Vec3, dir: Vec3, distance: f64) -> bool {
        let shadow_ray = Ray::new(point, dir);
        self.objects
            .iter()
            .any(|obj| obj.hit(&shadow_ray, T_MIN, distance).is_some())

    }

    // Step 11: does anything block this ray, anywhere along it? Used for the
    // ray aimed at a lamp in the map: it escapes, so it has no end point.
    pub fn blocked(&self, ray: &Ray) -> bool {
        self.closest_hit(ray).is_some()
    }

    pub fn trace(&self, ray: &Ray) -> Color {
        match self.closest_hit(ray) {
            Some(hit) => shade_pixel(self, &hit, ray),
            // Miss: the ray escapes, so return the light from that direction
            None => self.environment(ray.direction()),
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::Material;
    use crate::plane::Plane;
    use crate::sphere::Sphere;

    fn black() -> Color {
        Color::new(0.0, 0.0, 0.0)
    }

    fn mat(r: f64, g: f64, b: f64) -> Material {
        Material::lambert(Color::new(r, g, b))
    }

    #[test]
    fn nearest_shape_wins_regardless_of_order() {
        //Sphere on the ground
        let sphere = Sphere::new(Vec3::new(0.0, 1.0, 0.0), 1.0, mat(1.0, 0.0, 0.0));
        let ground = Plane::ground(0.0, mat(0.0, 1.0, 0.0));
        let ray = Ray::new(Vec3::new(0.0, 10.0, 0.0), Vec3::new(0.0, -1.0, 0.0));

        let mut a = Scene::new(black(), black());
        a.add(ground);
        a.add(sphere.clone());
        let mut b = Scene::new(black(), black());
        b.add(sphere);
        b.add(ground);

        for scene in [a, b] {
            let hit = scene.closest_hit(&ray).unwrap();
            assert!((hit.t - 8.0).abs() < 1e-9);
            assert_eq!(hit.material, mat(1.0, 0.0, 0.0));
        }
    }

    #[test]
    fn miss_is_background() {
        let bg = Color::new(0.2, 0.3, 0.4);
        let scene = Scene::new(bg, black());
        let ray = Ray::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -1.0));
        assert!(scene.closest_hit(&ray).is_none());
        assert_eq!(scene.trace(&ray), bg);
    }

    #[test]
    fn miss_is_environment_when_there_is_one() {
        // A 1x1 map is the same light in every direction.
        let mut scene = Scene::new(Color::new(0.2, 0.3, 0.4), black());
        scene.set_environment(EnvMap::from_pixels(1, 1, vec![Color::new(5.0, 4.0, 3.0)]));
        let ray = Ray::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -1.0));
        assert_eq!(scene.trace(&ray), Color::new(5.0, 4.0, 3.0));
    }

    #[test]
    fn point_under_sphere_is_in_shadow() {
        let mut scene = Scene::new(black(), black());
        scene.add(Sphere::new(Vec3::new(0.0, 2.0, 0.0), 1.0, mat(1.0, 1.0, 1.0)));
        let up = Vec3::new(0.0, 1.0, 0.0);
        // Light straight above at y = 10, sphere in between.
        assert!(scene.in_shadow(Vec3::new(0.0, 0.0, 0.0), up, 10.0));

        assert!(!scene.in_shadow(Vec3::new(5.0, 0.0, 0.0), up, 10.0));
    }

    #[test]
    fn objects_beyond_the_light_do_not_cast_shadows() {
        let mut scene = Scene::new(black(), black());
        scene.add(Sphere::new(Vec3::new(0.0, 8.0, 0.0), 1.0, mat(1.0, 1.0, 1.0)));
        //Shadow test
        assert!(!scene.in_shadow(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), 5.0));
    }
}