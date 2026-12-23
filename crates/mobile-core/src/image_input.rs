use base64::Engine;
use image::{ImageDecoder, ImageFormat, ImageReader, RgbImage};
use std::io::Cursor;

pub fn decode(data_url: &str) -> Result<RgbImage, String> {
    let (header, encoded) = data_url.split_once(',').ok_or("invalid_image")?;
    let format = match header {
        "data:image/png;base64" => ImageFormat::Png,
        "data:image/jpeg;base64" => ImageFormat::Jpeg,
        "data:image/webp;base64" => ImageFormat::WebP,
        _ => return Err("unsupported_image".into()),
    };
    if encoded.len() > 12 * 1024 * 1024 {
        return Err("image_too_large".into());
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .map_err(|_| "invalid_image_encoding")?;
    if bytes.len() > 8 * 1024 * 1024 {
        return Err("image_too_large".into());
    }
    let reader = ImageReader::with_format(Cursor::new(&bytes), format);
    let (width, height) = reader.into_dimensions().map_err(|e| e.to_string())?;
    if width == 0 || height == 0 || u64::from(width) * u64::from(height) > 20_000_000 {
        return Err("image_dimensions".into());
    }
    let mut reader = ImageReader::with_format(Cursor::new(bytes), format);
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(128 * 1024 * 1024);
    reader.limits(limits);
    let mut decoder = reader.into_decoder().map_err(|e| e.to_string())?;
    let orientation = decoder.orientation().map_err(|e| e.to_string())?;
    let mut image = image::DynamicImage::from_decoder(decoder).map_err(|e| e.to_string())?;
    image.apply_orientation(orientation);
    Ok(image.to_rgb8())
}

fn cubic(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        ((1.5 * x - 2.5) * x) * x + 1.0
    } else if x < 2.0 {
        (((-0.5 * x + 2.5) * x) - 4.0) * x + 2.0
    } else {
        0.0
    }
}
fn coefficients(size: usize, start: f64, end: f64, target: usize) -> Vec<(usize, Vec<i32>)> {
    let scale = (end - start) / target as f64;
    let filter_scale = scale.max(1.0);
    let support = filter_scale * 2.0;
    (0..target)
        .map(|out| {
            let center = start + (out as f64 + 0.5) * scale;
            let first = ((center - support + 0.5) as isize).max(0) as usize;
            let last = ((center + support + 0.5) as usize).min(size);
            let mut weights: Vec<f64> = (first..last)
                .map(|x| cubic((x as f64 - center + 0.5) / filter_scale))
                .collect();
            let total: f64 = weights.iter().sum();
            for value in &mut weights {
                *value /= total;
            }
            (
                first,
                weights
                    .into_iter()
                    .map(|x| (x * (1 << 22) as f64 + if x < 0.0 { -0.5 } else { 0.5 }) as i32)
                    .collect(),
            )
        })
        .collect()
}
fn clip(sum: i64) -> u8 {
    (sum >> 22).clamp(0, 255) as u8
}

// Separable fixed-point bicubic over the centered square ROI, matching the
// existing PIL ImageOps.fit path, including uint8 rounding between passes.
pub fn canonical(source: &RgbImage) -> RgbImage {
    canonical_size(source, 336)
}
pub fn canonical_size(source: &RgbImage, target: usize) -> RgbImage {
    let (width, height) = (source.width() as usize, source.height() as usize);
    if width == target && height == target {
        return source.clone();
    }
    let side = width.min(height) as f64;
    let left = (width as f64 - side) / 2.0;
    let top = (height as f64 - side) / 2.0;
    let xs = coefficients(width, left, left + side, target);
    let ys = coefficients(height, top, top + side, target);
    let first_y = ys.iter().map(|(start, _)| *start).min().unwrap();
    let last_y = ys
        .iter()
        .map(|(start, values)| start + values.len())
        .max()
        .unwrap();
    let mut intermediate = vec![0u8; target * (last_y - first_y) * 3];
    for y in first_y..last_y {
        for (x, (start, weights)) in xs.iter().enumerate() {
            for c in 0..3 {
                let sum = weights
                    .iter()
                    .enumerate()
                    .fold(1i64 << 21, |sum, (j, &weight)| {
                        sum + source.get_pixel((start + j) as u32, y as u32)[c] as i64
                            * weight as i64
                    });
                intermediate[((y - first_y) * target + x) * 3 + c] = clip(sum);
            }
        }
    }
    RgbImage::from_fn(target as u32, target as u32, |x, y| {
        let (start, weights) = &ys[y as usize];
        image::Rgb(std::array::from_fn(|c| {
            clip(
                weights
                    .iter()
                    .enumerate()
                    .fold(1i64 << 21, |sum, (j, &weight)| {
                        sum + intermediate[((start + j - first_y) * target + x as usize) * 3 + c]
                            as i64
                            * weight as i64
                    }),
            )
        }))
    })
}
pub fn normalize(rgb: &RgbImage) -> Vec<f32> {
    let mean = [0.48145466f32, 0.4578275, 0.40821073];
    let std = [0.26862954f32, 0.26130258, 0.27577711];
    let size = (rgb.width() * rgb.height()) as usize;
    let mut result = vec![0.0; size * 3];
    for (i, pixel) in rgb.pixels().enumerate() {
        for c in 0..3 {
            let scaled = (pixel[c] as f64 * (1.0 / 255.0)) as f32;
            result[c * size + i] = (scaled - mean[c]) / std[c];
        }
    }
    result
}
