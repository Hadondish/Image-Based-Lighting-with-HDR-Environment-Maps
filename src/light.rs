use crate:: vec3::{Color, Vec3};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointLight {
    pub position: Vec3,

    pub color: Color,
}

impl PointLight {
    pub fn new(position: Vec3, color: Color, intensity: f64) -> Self {
        assert!(intensity >= 0.0, "The Light intensity has to be non negative");
        Self {
            position, color: color * intensity,
        }
    }
}