//! Player settings: volume, quality, mouse and key bindings. Saved as one small versioned JSON file.

use std::path::{Path, PathBuf};

use bevy::prelude::*;
use serde::{Deserialize, Serialize};

use crate::actions::InputMap;

/// The settings file format version. Bump it when a field changes meaning.
pub const SETTINGS_VERSION: u32 = 1;

/// A graphics quality preset. One setting that moves several knobs together.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Quality {
    /// Small shadow map, no anti-aliasing.
    Low,
    /// Medium shadow map, 2x anti-aliasing where supported.
    Medium,
    /// Large shadow map, 4x anti-aliasing.
    #[default]
    High,
    /// Largest shadow map, 4x anti-aliasing.
    Ultra,
}

impl Quality {
    /// All presets, lowest first.
    pub const ALL: [Quality; 4] = [Quality::Low, Quality::Medium, Quality::High, Quality::Ultra];

    /// Name for menus.
    pub fn label(self) -> &'static str {
        match self {
            Quality::Low => "Low",
            Quality::Medium => "Medium",
            Quality::High => "High",
            Quality::Ultra => "Ultra",
        }
    }

    /// Side length of the sun shadow map in texels.
    pub fn shadow_map_size(self) -> usize {
        match self {
            Quality::Low => 1024,
            Quality::Medium => 2048,
            Quality::High => 4096,
            Quality::Ultra => 8192,
        }
    }

    /// Multisample anti-aliasing sample count.
    pub fn msaa_samples(self) -> u32 {
        match self {
            Quality::Low => 1,
            Quality::Medium => 2,
            Quality::High | Quality::Ultra => 4,
        }
    }

    /// The next preset, wrapping round. `step` is +1 or -1.
    pub fn cycle(self, step: i32) -> Quality {
        let i = Self::ALL.iter().position(|q| *q == self).unwrap_or(0) as i32;
        Self::ALL[(i + step).rem_euclid(Self::ALL.len() as i32) as usize]
    }
}

/// Everything the player can change in the settings menu.
#[derive(Resource, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// File format version.
    pub version: u32,
    /// Volume of everything, 0 to 1.
    pub master: f32,
    /// Music bus volume, 0 to 1.
    pub music: f32,
    /// Sound effects bus volume, 0 to 1.
    pub sfx: f32,
    /// Graphics preset.
    pub quality: Quality,
    /// Look speed multiplier. 1 is the default feel.
    pub mouse_sensitivity: f32,
    /// Flip vertical look.
    pub invert_y: bool,
    /// Key, mouse and gamepad bindings.
    pub bindings: InputMap,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            version: SETTINGS_VERSION,
            master: 0.8,
            music: 0.6,
            sfx: 0.8,
            quality: Quality::default(),
            mouse_sensitivity: 1.0,
            invert_y: false,
            bindings: InputMap::default(),
        }
    }
}

/// What went wrong reading or writing a file.
#[derive(Debug)]
pub enum FileError {
    /// The disk said no.
    Io(std::io::Error),
    /// The file is not valid JSON for this type.
    Parse(String),
    /// The file was written by a newer game. Loading it could lose data.
    TooNew {
        /// Version in the file.
        found: u32,
        /// Newest version this build understands.
        supported: u32,
    },
}

impl core::fmt::Display for FileError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            FileError::Io(e) => write!(f, "file error: {e}"),
            FileError::Parse(e) => write!(f, "bad file: {e}"),
            FileError::TooNew { found, supported } => {
                write!(f, "file version {found} is newer than this game supports ({supported})")
            }
        }
    }
}

impl std::error::Error for FileError {}

impl From<std::io::Error> for FileError {
    fn from(e: std::io::Error) -> Self {
        FileError::Io(e)
    }
}

/// Write a file so a crash never leaves half of it: write a temporary file, then rename over the target.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), FileError> {
    use std::io::{ErrorKind, Write};
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);

    let parent = path.parent().filter(|_| path.file_name().is_some())
        .ok_or_else(|| std::io::Error::new(ErrorKind::InvalidInput, "expected a file name"))?;
    std::fs::create_dir_all(parent)?;
    // Concurrent saves and files left by an interrupted write must not share a staging file.
    let (tmp, mut file) = loop {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let tmp = parent.join(format!(".ocak-{}-{id}.tmp", std::process::id()));
        if tmp == path {
            continue;
        }
        match std::fs::File::create_new(&tmp) {
            Ok(file) => break (tmp, file),
            Err(error) if error.kind() == ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.into()),
        }
    };
    let written = file.write_all(bytes);
    drop(file);
    let result = written.and_then(|()| std::fs::rename(&tmp, path));
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result.map_err(FileError::Io)
}

/// Do not let an older build overwrite progress or controls it cannot read.
pub(crate) fn write_versioned(path: &Path, data: &impl Serialize, supported: u32) -> Result<(), FileError> {
    #[derive(Deserialize)]
    struct Header {
        version: u64,
    }

    match std::fs::File::open(path) {
        Ok(file) => {
            match serde_json::from_reader::<_, Header>(std::io::BufReader::new(file)) {
                Ok(header) if header.version > u64::from(supported) => {
                    let found = u32::try_from(header.version)
                        .map_err(|_| FileError::Parse("invalid version".to_string()))?;
                    return Err(FileError::TooNew { found, supported });
                }
                Err(e) if e.is_io() => return Err(std::io::Error::from(e).into()),
                _ => {}
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    let bytes = serde_json::to_vec_pretty(data).map_err(|e| FileError::Parse(e.to_string()))?;
    write_atomic(path, &bytes)
}

impl Settings {
    /// Pull every value back into its allowed range and fix up the bindings.
    pub fn sanitize(&mut self) {
        self.master = self.master.clamp(0.0, 1.0);
        self.music = self.music.clamp(0.0, 1.0);
        self.sfx = self.sfx.clamp(0.0, 1.0);
        self.mouse_sensitivity = self.mouse_sensitivity.clamp(0.1, 4.0);
        if !self.master.is_finite() || !self.music.is_finite() || !self.sfx.is_finite() {
            let d = Settings::default();
            (self.master, self.music, self.sfx) = (d.master, d.music, d.sfx);
        }
        self.bindings.fill_missing();
        self.version = SETTINGS_VERSION;
    }

    /// Serialise to pretty JSON.
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default()
    }

    /// Parse from JSON. Missing fields take their defaults, so old files keep working.
    pub fn from_json(text: &str) -> Result<Settings, FileError> {
        let raw: serde_json::Value = serde_json::from_str(text).map_err(|e| FileError::Parse(e.to_string()))?;
        let found = raw.get("version").and_then(|v| v.as_u64()).unwrap_or(1) as u32;
        if found > SETTINGS_VERSION {
            return Err(FileError::TooNew { found, supported: SETTINGS_VERSION });
        }
        let mut settings: Settings = serde_json::from_value(raw).map_err(|e| FileError::Parse(e.to_string()))?;
        settings.sanitize();
        Ok(settings)
    }

    /// Save to `dir/settings.json`.
    pub fn save(&self, dir: &Path) -> Result<(), FileError> {
        if self.version > SETTINGS_VERSION {
            return Err(FileError::TooNew { found: self.version, supported: SETTINGS_VERSION });
        }
        if ![self.master, self.music, self.sfx, self.mouse_sensitivity].into_iter().all(f32::is_finite) {
            return Err(FileError::Parse("non-finite player setting".to_string()));
        }
        write_versioned(&dir.join(SETTINGS_FILE), self, SETTINGS_VERSION)
    }

    /// Load from `dir/settings.json`. A missing or broken file gives the defaults and says why.
    pub fn load(dir: &Path) -> (Settings, Option<FileError>) {
        match std::fs::read_to_string(dir.join(SETTINGS_FILE)) {
            Ok(text) => match Settings::from_json(&text) {
                Ok(s) => (s, None),
                Err(e) => (Settings::default(), Some(e)),
            },
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (Settings::default(), None),
            Err(e) => (Settings::default(), Some(e.into())),
        }
    }
}

/// File name of the settings file.
pub const SETTINGS_FILE: &str = "settings.json";

/// Where this game keeps its files. Set it once at start up.
#[derive(Resource, Clone, Debug, PartialEq, Eq)]
pub struct DataDir(pub PathBuf);

impl DataDir {
    /// The usual per-user folder for `game`, or the folder named by the `OCAK_DATA_DIR` environment variable.
    ///
    /// Windows: `%APPDATA%\game`. macOS: `~/Library/Application Support/game`. Others: `~/.local/share/game`.
    pub fn for_game(game: &str) -> Self {
        if let Ok(dir) = std::env::var("OCAK_DATA_DIR") {
            return Self(PathBuf::from(dir));
        }
        let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from);
        let base = if cfg!(target_os = "windows") {
            std::env::var_os("APPDATA").map(PathBuf::from).or(home)
        } else if cfg!(target_os = "macos") {
            home.map(|h| h.join("Library").join("Application Support"))
        } else {
            std::env::var_os("XDG_DATA_HOME")
                .map(PathBuf::from)
                .or_else(|| home.map(|h| h.join(".local").join("share")))
        };
        Self(base.unwrap_or_else(|| PathBuf::from(".")).join(game))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actions::{Action, Binding};

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ocak_game_test_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn settings_round_trip_through_a_file() {
        let dir = temp_dir("settings_rt");
        let mut s = Settings { master: 0.3, music: 0.0, quality: Quality::Ultra, invert_y: true, ..Default::default() };
        s.mouse_sensitivity = 2.5;
        s.bindings.rebind(Action::Jump, Binding::Key(KeyCode::KeyJ));
        s.save(&dir).unwrap();
        let (back, error) = Settings::load(&dir);
        assert!(error.is_none());
        assert_eq!(back, s);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn missing_file_gives_defaults_without_error() {
        let (s, e) = Settings::load(&temp_dir("settings_missing"));
        assert_eq!(s, Settings::default());
        assert!(e.is_none());
    }

    #[test]
    fn broken_file_gives_defaults_and_an_error() {
        let dir = temp_dir("settings_broken");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(SETTINGS_FILE), "{ not json").unwrap();
        let (s, e) = Settings::load(&dir);
        assert_eq!(s, Settings::default());
        assert!(matches!(e, Some(FileError::Parse(_))));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn newer_file_is_refused_not_overwritten_silently() {
        let err = Settings::from_json(r#"{"version": 99}"#).unwrap_err();
        assert!(matches!(err, FileError::TooNew { found: 99, .. }));
    }

    #[test]
    fn old_file_with_few_fields_still_loads() {
        let s = Settings::from_json(r#"{"version":1,"master":0.25}"#).unwrap();
        assert_eq!(s.master, 0.25);
        assert_eq!(s.bindings, InputMap::default());
        assert_eq!(s.quality, Quality::High);
    }

    #[test]
    fn out_of_range_values_are_clamped() {
        let s = Settings::from_json(r#"{"master":7.0,"sfx":-2.0,"mouse_sensitivity":99.0}"#).unwrap();
        assert_eq!(s.master, 1.0);
        assert_eq!(s.sfx, 0.0);
        assert_eq!(s.mouse_sensitivity, 4.0);
    }

    #[test]
    fn quality_cycles_both_ways() {
        assert_eq!(Quality::Ultra.cycle(1), Quality::Low);
        assert_eq!(Quality::Low.cycle(-1), Quality::Ultra);
        assert_eq!(Quality::Medium.cycle(1), Quality::High);
        assert!(Quality::Low.shadow_map_size() < Quality::Ultra.shadow_map_size());
    }

    #[test]
    fn atomic_write_replaces_the_file() {
        let dir = temp_dir("atomic");
        let path = dir.join("a.txt");
        write_atomic(&path, b"one").unwrap();
        write_atomic(&path, b"two").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "two");
        assert!(!path.with_extension("tmp").exists());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn saving_does_not_consume_an_unrelated_temporary_file() {
        let dir = temp_dir("neighbour");
        std::fs::create_dir_all(&dir).unwrap();
        let sibling = dir.join("settings.tmp");
        std::fs::write(&sibling, b"other work").unwrap();
        Settings::default().save(&dir).unwrap();
        assert_eq!(std::fs::read(&sibling).unwrap(), b"other work");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn invalid_controls_leave_saved_bindings_intact() {
        let dir = temp_dir("controls");
        let mut settings = Settings::default();
        settings.bindings.rebind(Action::Jump, Binding::Key(KeyCode::KeyJ));
        settings.save(&dir).unwrap();
        let mut bad = settings.clone();
        bad.mouse_sensitivity = f32::NAN;
        assert!(bad.save(&dir).is_err());
        assert_eq!(Settings::load(&dir).0, settings);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_failed_rename_leaves_no_staging_file() {
        let dir = temp_dir("failed_rename");
        let target = dir.join("already_a_directory");
        std::fs::create_dir_all(&target).unwrap();
        assert!(write_atomic(&target, b"cannot replace a directory").is_err());
        assert!(target.is_dir());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn editing_defaults_does_not_replace_a_newer_settings_file() {
        let dir = temp_dir("future");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(SETTINGS_FILE);
        let future = br#"{"version":99,"customControls":"shortcuts"}"#;
        std::fs::write(&path, future).unwrap();
        let (mut settings, error) = Settings::load(&dir);
        assert!(matches!(error, Some(FileError::TooNew { found: 99, .. })));
        settings.invert_y = true;
        assert!(matches!(settings.save(&dir), Err(FileError::TooNew { found: 99, .. })));
        assert_eq!(std::fs::read(path).unwrap(), future);
        let _ = std::fs::remove_dir_all(dir);
    }
}
