//! Write a complete screenshot before replacing the previous one.
extern crate std;

use self::std::{
    boxed::Box,
    format, fs,
    io::{BufWriter, Write},
    path::Path,
};
use crate::{image::ImageFormat, prelude::Image};

/// Save an 8-bit camera target as RGB, excluding the brightness stored in alpha.
pub fn save(path: &Path, image: &Image) -> Result<(), Box<dyn std::error::Error>> {
    let png = ImageFormat::from_extension("png")
        .and_then(|format| format.as_image_crate_format())
        .ok_or("enable the png feature to save pictures")?;
    let pixels = image.clone().try_into_dynamic()?.into_rgb8();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let pending = path.with_extension(format!("{}.pending", std::process::id()));
    let file = fs::File::create_new(&pending)?;
    let result = (|| {
        let mut writer = BufWriter::new(file);
        pixels.write_to(&mut writer, png)?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
        drop(writer);
        fs::rename(&pending, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(pending);
    }
    result
}
