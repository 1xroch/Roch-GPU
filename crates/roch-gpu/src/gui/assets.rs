//! Embedded images: multi-size .ico on Windows (avoids duplicating the 256 px PNG), PNG on Linux.

use std::sync::{Arc, OnceLock};

use eframe::egui::{self, IconData};

#[cfg(not(windows))]
pub const ICON_PNG: &[u8] = include_bytes!("../../assets/icon.png");
#[cfg(any(windows, test))]
pub const ICO: &[u8] = include_bytes!("../../assets/RochGPU.ico");

/// Decode a PNG to (rgba, width, height) directly via `png` (avoiding pulling in the full `image` crate).
pub fn png_rgba(bytes: &[u8]) -> Option<(Vec<u8>, u32, u32)> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().ok()?;
    let mut buf = vec![0u8; reader.output_buffer_size()?];
    let info = reader.next_frame(&mut buf).ok()?;
    let pixels = &buf[..info.buffer_size()];
    let rgba = match info.color_type {
        png::ColorType::Rgba => pixels.to_vec(),
        png::ColorType::Rgb => {
            let mut out = Vec::with_capacity((info.width * info.height * 4) as usize);
            for &[r, g, b] in pixels.as_chunks::<3>().0 {
                out.extend_from_slice(&[r, g, b, 255]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            let mut out = Vec::with_capacity((info.width * info.height * 4) as usize);
            for &[g, a] in pixels.as_chunks::<2>().0 {
                out.extend_from_slice(&[g, g, g, a]);
            }
            out
        }
        png::ColorType::Grayscale => {
            let mut out = Vec::with_capacity((info.width * info.height * 4) as usize);
            for &g in pixels {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        png::ColorType::Indexed => return None,
    };
    Some((rgba, info.width, info.height))
}

/// The frame of an .ico closest to `size` px, decoded. Only PNG-compressed frames are read (the
/// shipped icon stores every frame that way).
#[cfg(any(windows, test))]
pub fn ico_frame_rgba(ico: &[u8], size: u32) -> Option<(Vec<u8>, u32, u32)> {
    let u16_at = |o: usize| ico.get(o..o + 2).map(|b| u16::from_le_bytes([b[0], b[1]]));
    let u32_at = |o: usize| ico.get(o..o + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    if u16_at(2)? != 1 {
        return None;
    }
    let count = u16_at(4)? as usize;
    let mut best: Option<(u32, usize, usize)> = None;
    for i in 0..count {
        let e = 6 + i * 16;
        let w = match *ico.get(e)? {
            0 => 256,
            w => w as u32,
        };
        let len = u32_at(e + 8)? as usize;
        let off = u32_at(e + 12)? as usize;
        let diff = w.abs_diff(size);
        if best.is_none_or(|(d, _, _)| diff < d) {
            best = Some((diff, off, len));
        }
    }
    let (_, off, len) = best?;
    let data = ico.get(off..off.checked_add(len)?)?;
    if !data.starts_with(b"\x89PNG") {
        return None;
    }
    png_rgba(data)
}

/// The window icon, decoded once: 48 px frame from the .ico on Windows (9 KiB vs 256 KiB RGBA,
/// crisp at up to 200% DPI) and PNG on Linux.
pub fn window_icon() -> Arc<IconData> {
    static ICON: OnceLock<Arc<IconData>> = OnceLock::new();
    ICON.get_or_init(|| {
        #[cfg(windows)]
        let decoded = ico_frame_rgba(ICO, 48);
        #[cfg(not(windows))]
        let decoded = png_rgba(ICON_PNG);
        match decoded {
            Some((rgba, width, height)) => Arc::new(IconData { rgba, width, height }),
            None => Arc::new(IconData::default()),
        }
    })
    .clone()
}

/// The icon as a texture for the 24 px dragon in the title strip.
pub fn icon_texture(ctx: &egui::Context) -> Option<egui::TextureHandle> {
    let icon = window_icon();
    if icon.rgba.is_empty() {
        return None;
    }
    let image = egui::ColorImage::from_rgba_unmultiplied([icon.width as usize, icon.height as usize], &icon.rgba);
    Some(ctx.load_texture("roch_icon", image, egui::TextureOptions::LINEAR))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_icons_decode() {
        let (rgba, w, h) = ico_frame_rgba(ICO, 16).unwrap();
        assert_eq!((w, h), (16, 16));
        assert_eq!(rgba.len(), 16 * 16 * 4);
        let (_, w48, h48) = ico_frame_rgba(ICO, 48).unwrap();
        assert_eq!((w48, h48), (48, 48));
        assert!(!window_icon().rgba.is_empty());
    }
}
