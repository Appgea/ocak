//! Write a complete screenshot before replacing the previous one.
extern crate std;

use self::std::{boxed::Box, fs, path::Path};
use crate::{
    image::{save_screenshot, ImageFormat},
    prelude::Image,
};

/// Save an 8-bit camera target as RGB, excluding the brightness stored in alpha.
pub fn save(path: &Path, image: &Image) -> Result<(), Box<dyn std::error::Error>> {
    let png = ImageFormat::from_extension("png")
        .and_then(|format| format.as_image_crate_format())
        .ok_or("enable the png feature to save pictures")?;
    let pixels = image.try_to_rgb8()?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    save_screenshot(path, &pixels.into(), png)?;
    Ok(())
}
