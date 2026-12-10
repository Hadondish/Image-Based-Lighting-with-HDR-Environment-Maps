// Tone mapping: from computed light (0 .. thousands) to a display value (0 .. 1).
// IBL lecture slides 11-13; 
//
//   1. exposure:  c = color * exposure           a brightness you choose
//   2. Reinhard:  c = c / (1 + c)                0..infinity -> 0..1, per channel
//   3. gamma:     c = c ^ (1 / 2.2)              the encoding displays expect
//
// Worked example, one channel: color 8.0, exposure 0.5
//   8.0 * 0.5 = 4.0  ->  4.0 / 5.0 = 0.8  ->  0.8 ^ (1/2.2) = 0.90  ->  byte 230
//
// Average the samples FIRST, tone map LAST.

use crate::vec3::Color;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ToneOperator {
    // Cut everything above 1 off at 1 (bright areas burn out to white).
    Clip,
    // c / (1 + c): bright areas are squeezed, never cut off.
    Reinhard,
}

pub fn tone_map(color: Color, exposure: f64, op: ToneOperator) -> Color {
    let c = color * exposure;
    let c = match op {
        ToneOperator::Clip => Color::new(c.x.min(1.0), c.y.min(1.0), c.z.min(1.0)),
        ToneOperator::Reinhard => Color::new(c.x / (1.0 + c.x), c.y / (1.0 + c.y), c.z / (1.0 + c.z)),
    };
    gamma(c)
}

/// Raise each channel to 1/2.2. Negative values (never expected) become 0.
pub fn gamma(c: Color) -> Color {
    let g = |x: f64| x.max(0.0).powf(1.0 / 2.2);
    Color::new(g(c.x), g(c.y), g(c.z))
}

/// Exposure in photographers' stops: +1 stop doubles the light.
pub fn stops(n: f64) -> f64 {
    2f64.powf(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lecture_worked_example() {
        let c = tone_map(Color::new(8.0, 8.0, 8.0), 0.5, ToneOperator::Reinhard);
        assert!((c.x - 0.8f64.powf(1.0 / 2.2)).abs() < 1e-12);
        assert_eq!((c.x * 255.0).round() as u8, 230);
    }

    #[test]
    fn reinhard_never_reaches_one_but_clip_does() {
        let lamp = Color::new(2061.0, 2061.0, 2061.0);
        assert!(tone_map(lamp, 1.0, ToneOperator::Reinhard).x < 1.0);
        assert_eq!(tone_map(lamp, 1.0, ToneOperator::Clip).x, 1.0);
        // Reinhard keeps a brighter input brighter; clip can't tell them apart.
        let sky = Color::new(3.0, 3.0, 3.0);
        assert!(tone_map(lamp, 1.0, ToneOperator::Reinhard).x > tone_map(sky, 1.0, ToneOperator::Reinhard).x);
        assert_eq!(tone_map(sky, 1.0, ToneOperator::Clip).x, 1.0);
    }

    #[test]
    fn stops_double() {
        assert_eq!(stops(1.0), 2.0);
        assert_eq!(stops(-2.0), 0.25);
    }
}