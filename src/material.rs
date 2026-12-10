use crate::ray::Ray;
use crate::scene::Scene;
use crate::shape::Hit;
use crate::vec3::Color;

const SHADOW_BIAS:  f64 = 1e-2; // get rid of shadow acne through shadow rays off surface

// Final project: how light leaves a surface. Both the point-light shader
// (shade_pixel) and the image-based-lighting tracer (ibl.rs) read this.
//   Diffuse   matte / Blinn-Phong, the surfaces from earlier stages
//   Mirror    perfect reflection, tinted by `specular` (chrome)
//   Glass     solid glass with index of refraction `ior`: Fresnel reflection
//             plus Snell refraction (the glass ball)
//   ThinGlass a single glass sheet: Fresnel reflection, light passes straight
//             through (car windows: one surface with no thickness)
//   Coated    colored diffuse paint under a clear coat: Fresnel decides
//             between a mirror reflection and the diffuse paint (car paint)
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Surface {
    Diffuse,
    Mirror,
    Glass { ior: f64 },
    ThinGlass { ior: f64 },
    Coated { ior: f64 },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Material {

    // Diffuse Color, base color under light
    pub diffuse: Color,
    
    //Specular Color (for a mirror: how much of each color it reflects)
    pub specular: Color,

    // Phong Power p
    pub shininess: f64,

    // Final project: what kind of surface this is
    pub surface: Surface,
}

impl Material {
    pub fn new(diffuse: Color, specular: Color, shininess: f64) -> Self {
        assert!(shininess >= 0.0, "shininess has to be nonnegative");
        Self {
            diffuse,
            specular,
            shininess,
            surface: Surface::Diffuse,
        }
    }

    pub fn lambert(diffuse: Color) -> Self {
        Self::new(diffuse, Color::new( 0.0, 0.0, 0.0), 1.0)
    }

    pub fn blinn_phong(diffuse: Color, specular_strength: f64, shininess: f64) -> Self {
        let s = specular_strength;
        Self::new(diffuse, Color::new(s,s,s), shininess)
    }

    // Final project: solid glass. ior = index of refraction (1.5 for ordinary
    // glass). `tint` is the color light picks up passing through (white = clear).
    pub fn glass(ior: f64, tint: Color) -> Self {
        Self {
            surface: Surface::Glass { ior },
            ..Self::new(tint, Color::new(1.0, 1.0, 1.0), 200.0)
        }
    }

    // Final project: one sheet of glass (no thickness), for car windows.
    pub fn thin_glass(ior: f64, tint: Color) -> Self {
        Self {
            surface: Surface::ThinGlass { ior },
            ..Self::new(tint, Color::new(1.0, 1.0, 1.0), 200.0)
        }
    }

    // Final project: car paint, a colored diffuse base under a clear coat (ior 1.5).
    pub fn car_paint(color: Color) -> Self {
        Self {
            surface: Surface::Coated { ior: 1.5 },
            ..Self::new(color, Color::new(0.6, 0.6, 0.6), 120.0)
        }
    }

    // Final project: a mirror that reflects `tint` of the light (0.9 grey = chrome).
    pub fn mirror(tint: Color) -> Self {
        Self {
            surface: Surface::Mirror,
            ..Self::new(Color::new(0.0, 0.0, 0.0), tint, 200.0)
        }
    }
}


pub fn shade_pixel(scene: &Scene, hit: &Hit, ray: &Ray) -> Color {
    let m = &hit.material;
    let n = hit.normal;
    let v = (ray.direction() * -1.0).normalize(); // go towards the eye

    let mut color = scene.ambient * m.diffuse;

    for light in &scene.lights {
        let to_light = light.position - hit.point;
        let distance = to_light.length();
        let l = to_light * (1.0 / distance);

        let n_dot_1 = n.dot(l);
        if n_dot_1 <= 0.0 {
            continue;
        }
    

    // Hard shadows, between point and light blocks this
    let shadow_origin = hit.point + n * SHADOW_BIAS;
    if scene.in_shadow(shadow_origin, l, distance) {
        continue;
    }

    let diffuse = m.diffuse * n_dot_1;

    let h = (l + v).normalize();
    let spec_amount = n.dot(h).max(0.0).powf(m.shininess);
    let specular = m.specular * spec_amount;

    color = color + light.color * (diffuse + specular);
}

color
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::light::PointLight;
    use crate::plane::Plane;
    use crate::vec3::Vec3;

    const EPS: f64 = 1e-9;
 
    fn black() -> Color {
        Color::new(0.0, 0.0, 0.0)
    }
 
    fn white() -> Color {
        Color::new(1.0, 1.0, 1.0)
    }
 
    // Ground scnee
    fn ground_scene(material: Material, light_pos: Vec3, ambient: f64) -> (Scene, Ray) {
        let mut scene = Scene::new(black(), Color::new(ambient, ambient, ambient));
        scene.add(Plane::ground(0.0, material));
        scene.add_light(PointLight::new(light_pos, white(), 1.0));
        let ray = Ray::new(Vec3::new(0.0, 5.0, 0.0), Vec3::new(0.0, -1.0, 0.0));
        (scene, ray)
    }

    #[test]
     fn ground_lit_from_above() {
        //should have light from above ground
        
        let kd = Color::new(0.8, 0.4, 0.2);
        let (scene, ray) = ground_scene(Material::lambert(kd), Vec3::new(0.0, 10.0, 0.0), 0.1);
        let c = scene.trace(&ray);

        assert!((c.x - 0.88).abs() < EPS); 
        assert!((c.y - 0.44).abs() < EPS); 
        assert!((c.z - 0.22).abs() < EPS); 
    }

    #[test]
    fn old_materials_are_diffuse_and_mirror_is_mirror() {
        assert_eq!(Material::lambert(white()).surface, Surface::Diffuse);
        assert_eq!(Material::blinn_phong(white(), 0.5, 20.0).surface, Surface::Diffuse);
        let chrome = Material::mirror(Color::new(0.9, 0.9, 0.9));
        assert_eq!(chrome.surface, Surface::Mirror);
        assert_eq!(chrome.specular, Color::new(0.9, 0.9, 0.9));
    }
}