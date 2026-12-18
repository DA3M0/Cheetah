//! Engine-side image preprocessing (Part E1.3): decode → resize to the
//! declared base resolution → channel-first f32 normalization. The
//! parameters (size, mean, std) come from the model's declaration — the
//! preprocessing CODE is platform, the parameters are data.

use crate::chat::registry::ImageTextSpec;
use image::imageops::FilterType;

/// Decodes an encoded image (PNG/JPEG/WebP — whatever the `image` crate
/// reads), resizes to the declared `image_size × image_size`, and returns
/// the channel-first normalized tensor `[3, size, size]`.
pub(crate) fn preprocess(bytes: &[u8], spec: &ImageTextSpec) -> Result<Vec<f32>, String> {
    let decoded = image::load_from_memory(bytes)
        .map_err(|error| format!("Failed to decode the image: {error}"))?;
    let resized = decoded.resize_exact(
        spec.image_size as u32,
        spec.image_size as u32,
        FilterType::CatmullRom,
    );
    let rgb = resized.to_rgb8();
    let size = spec.image_size;
    let plane = size * size;
    let mut out = vec![0f32; 3 * plane];
    for channel in 0..3 {
        let mean = spec.norm_mean[channel];
        let std = spec.norm_std[channel];
        for y in 0..size {
            for x in 0..size {
                let target = channel * plane + y * size + x;
                out[target] = (rgb.get_pixel(x as u32, y as u32)[channel] as f32 / 255.0 - mean)
                    / std;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> ImageTextSpec {
        ImageTextSpec {
            patch_size: 14,
            image_size: 384,
            vision_hidden_size: 1152,
            vision_feature_layer: -1,
            image_token_id: 151646,
            projector_output: 896,
            norm_mean: [0.5, 0.5, 0.5],
            norm_std: [0.5, 0.5, 0.5],
        }
    }

    /// A synthetic image encoded through the same crate — the round trip
    /// must produce the declared shape with normalized values in range.
    #[test]
    fn decode_resize_normalize_round_trip() {
        let spec = spec();
        let buffer = image::Rgb32FImage::new(100, 100);
        let mut png = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb32F(buffer)
            .write_to(&mut png, image::ImageFormat::Png)
            .unwrap();
        let pixels = preprocess(png.get_ref(), &spec).unwrap();
        assert_eq!(pixels.len(), 3 * 384 * 384);
        for value in &pixels {
            assert!(
                value.is_finite() && *value >= -4.0 && *value <= 4.0,
                "normalized pixel out of range: {value}"
            );
        }
    }

    /// Garbage bytes surface as a clean error, never a panic.
    #[test]
    fn garbage_bytes_error_cleanly() {
        assert!(preprocess(b"not an image", &spec()).is_err());
    }
}
