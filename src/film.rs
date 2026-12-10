use crate::tonemap::{tone_map, ToneOperator};
use crate::vec3::Color;
use image::{ImageResult, Rgb, RgbImage};
use std::path::Path;

// Have to add image by running 'cargo add image'

#[derive(Debug, Clone)]
pub struct Film {
    width: u32,
    height: u32,
    pixels: Vec<Color>,
}

impl Film {
    pub fn new (width: u32, height: u32) -> Self {
        Self::with_color(width, height, Color::new(0.0, 0.0, 0.0))
    }

    pub fn with_color(width: u32, height: u32, color: Color) -> Self {
        assert!(width > 0 && height > 0, "Film Dimensions must be a non zero digit");
        Self {
            width, height, pixels: vec![color; (width * height) as usize] }

    }

    pub fn width(&self) -> u32 { self.width }
    pub fn height(&self) -> u32 { self.height }
    pub fn aspect(&self) -> f64 { self.width as f64 / self.height as f64 }

    fn index(&self, x: u32, y: u32) -> usize {
        assert!(x < self.width && y < self.height, "Pixel ({x}, {y}) out of bounds for {}x{} film", self.width, self.height);
        (y * self.width + x) as usize
    }

    pub fn set_pixel(&mut self, x: u32, y: u32, color: Color) {
        let i = self.index(x,y);
        self.pixels[i] = color;

    }

    pub fn get_pixel(&self, x: u32, y: u32) -> Color {
        self.pixels[self.index(x,y)]
    }

    fn to_u8(c: f64) -> u8 {
        (c.clamp(0.0, 1.0) * 255.0).round() as u8
    }

    pub fn to_image(&self) -> RgbImage {
        RgbImage::from_fn(self.width, self.height, |x, y| {
            let c = self.get_pixel(x, y);
            Rgb([Self::to_u8(c.x), Self::to_u8(c.y), Self::to_u8(c.z)])
        })
    }

    // Make film transformation for PNG File
    pub fn save_png<P: AsRef<Path>>(&self, path: P) -> ImageResult<()> {
        self.to_image().save_with_format(path, image::ImageFormat::Png)
    }

    // Final project: save HDR (linear) light as a PNG.
    // Each pixel goes through exposure -> tone curve -> gamma (tonemap.rs).
    // save_png above stays as it was (just clips) for the earlier stages.
    pub fn save_tonemapped<P: AsRef<Path>>(&self, path: P, exposure: f64, op: ToneOperator) -> ImageResult<()> {
        let img = RgbImage::from_fn(self.width, self.height, |x, y| {
            let c = tone_map(self.get_pixel(x, y), exposure, op);
            Rgb([Self::to_u8(c.x), Self::to_u8(c.y), Self::to_u8(c.z)])
        });
        img.save_with_format(path, image::ImageFormat::Png)
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    fn out_path(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join("Ray tracer film test");
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    #[test]
    fn tonemapped_png_keeps_bright_pixels_below_white() {
        // A pixel 1000x brighter than white: clipping would make it 255,
        // Reinhard keeps it just under, and a dark pixel stays dark.
        let mut film = Film::new(2, 1);
        film.set_pixel(0, 0, Color::new(1000.0, 1000.0, 1000.0));
        film.set_pixel(1, 0, Color::new(0.01, 0.01, 0.01));
        let path = out_path("tonemapped.png");
        film.save_tonemapped(&path, 1.0, ToneOperator::Reinhard).unwrap();
        let img = image::open(&path).unwrap().to_rgb8();
        assert!(img.get_pixel(0, 0)[0] >= 254);
        assert!(img.get_pixel(1, 0)[0] < 40);
    }
}