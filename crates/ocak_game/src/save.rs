//! Save games: one versioned JSON file per slot, with a step by step upgrade from every older version.
//!
//! Format history:
//! - v1: `{ "version": 1, "position": [x, y, z], "yaw": f, "play_time": secs }`
//! - v2: the player and camera are separate blocks, and a stats block counts jumps.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::settings::{FileError, write_versioned};

/// The newest save format this build writes and reads.
pub const SAVE_VERSION: u32 = 2;

/// The player's body.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PlayerSave {
    /// Feet position.
    pub position: [f32; 3],
    /// Which way the body faces, radians.
    pub yaw: f32,
}

/// The camera rig.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CameraSave {
    /// Horizontal angle, radians.
    pub yaw: f32,
    /// Vertical angle, radians.
    pub pitch: f32,
}

impl Default for CameraSave {
    fn default() -> Self {
        Self { yaw: 0.0, pitch: -0.28 }
    }
}

/// Counters worth keeping.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StatsSave {
    /// Seconds spent in the Playing state.
    pub play_time: f64,
    /// Jumps made.
    pub jumps: u32,
}

/// One save game.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SaveData {
    /// Format version. Always `SAVE_VERSION` for data this build writes.
    pub version: u32,
    /// The player.
    pub player: PlayerSave,
    /// The camera.
    pub camera: CameraSave,
    /// The counters.
    pub stats: StatsSave,
}

impl Default for SaveData {
    fn default() -> Self {
        Self::new(PlayerSave::default(), CameraSave::default(), StatsSave::default())
    }
}

/// A named place to save.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaveSlot {
    /// The quick save slot.
    Quick,
    /// A numbered slot.
    Numbered(u8),
}

impl SaveSlot {
    /// File name of the slot.
    pub fn file_name(self) -> String {
        match self {
            SaveSlot::Quick => "save_quick.json".to_string(),
            SaveSlot::Numbered(n) => format!("save_{n}.json"),
        }
    }
}

impl SaveData {
    /// Build a save from the live game.
    pub fn new(player: PlayerSave, camera: CameraSave, stats: StatsSave) -> Self {
        Self { version: SAVE_VERSION, player, camera, stats }
    }

    /// Serialise to pretty JSON.
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default()
    }

    /// Parse any supported version and upgrade it to the current one.
    pub fn from_json(text: &str) -> Result<SaveData, FileError> {
        let mut value: Value = serde_json::from_str(text).map_err(|e| FileError::Parse(e.to_string()))?;
        let found = value
            .get("version")
            .and_then(Value::as_u64)
            .ok_or_else(|| FileError::Parse("missing version".to_string()))?;
        let found = u32::try_from(found).map_err(|_| FileError::Parse("invalid version".to_string()))?;
        if found > SAVE_VERSION {
            return Err(FileError::TooNew { found, supported: SAVE_VERSION });
        }
        if found == 0 {
            return Err(FileError::Parse("version 0 never existed".to_string()));
        }
        let mut version = found;
        while version < SAVE_VERSION {
            match version {
                1 => migrate_v1_to_v2(&mut value),
                _ => return Err(FileError::Parse(format!("no upgrade path from version {version}"))),
            }
            version += 1;
        }
        let mut data: SaveData = serde_json::from_value(value).map_err(|e| FileError::Parse(e.to_string()))?;
        data.version = SAVE_VERSION;
        data.validate()?;
        Ok(data)
    }

    fn validate(&self) -> Result<(), FileError> {
        if self.version != SAVE_VERSION {
            return Err(FileError::Parse(format!("expected save version {SAVE_VERSION}")));
        }
        if !self.player.position.iter().all(|v| v.is_finite()) || !self.player.yaw.is_finite() {
            return Err(FileError::Parse("position is not a number".to_string()));
        }
        if !self.camera.yaw.is_finite() || !self.camera.pitch.is_finite() {
            return Err(FileError::Parse("camera angle is not a number".to_string()));
        }
        if !self.stats.play_time.is_finite() {
            return Err(FileError::Parse("play time is not a number".to_string()));
        }
        Ok(())
    }

    /// Write to `dir` in `slot`.
    pub fn save(&self, dir: &Path, slot: SaveSlot) -> Result<PathBuf, FileError> {
        // A non-finite float becomes JSON null, which a later load cannot read.
        self.validate()?;
        let path = dir.join(slot.file_name());
        write_versioned(&path, self, SAVE_VERSION)?;
        Ok(path)
    }

    /// Read `slot` from `dir`.
    pub fn load(dir: &Path, slot: SaveSlot) -> Result<SaveData, FileError> {
        let text = std::fs::read_to_string(dir.join(slot.file_name()))?;
        SaveData::from_json(&text)
    }

    /// True if the slot has a file.
    pub fn exists(dir: &Path, slot: SaveSlot) -> bool {
        dir.join(slot.file_name()).is_file()
    }
}

fn migrate_v1_to_v2(value: &mut Value) {
    let position = value.get("position").cloned().unwrap_or_else(|| json!([0.0, 0.0, 0.0]));
    let yaw = value.get("yaw").cloned().unwrap_or(json!(0.0));
    let play_time = value.get("play_time").cloned().unwrap_or(json!(0.0));
    *value = json!({
        "version": 2,
        "player": { "position": position, "yaw": yaw },
        "camera": { "yaw": 0.0, "pitch": -0.28 },
        "stats": { "play_time": play_time, "jumps": 0 },
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> SaveData {
        SaveData::new(
            PlayerSave { position: [1.5, 0.25, -7.0], yaw: 2.0 },
            CameraSave { yaw: 0.7, pitch: -0.4 },
            StatsSave { play_time: 123.5, jumps: 17 },
        )
    }

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ocak_game_save_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn round_trip_in_memory() {
        let data = sample();
        assert_eq!(SaveData::from_json(&data.to_json()).unwrap(), data);
    }

    #[test]
    fn a_fresh_save_uses_the_current_format() {
        let fresh = SaveData::default();
        assert_eq!(SaveData::from_json(&fresh.to_json()).unwrap(), fresh);
    }

    #[test]
    fn a_bad_frame_cannot_replace_the_last_good_quicksave() {
        let dir = temp_dir("bad_frame");
        let slot = SaveSlot::Quick;
        let good = sample();
        let path = good.save(&dir, slot).unwrap();
        let original = std::fs::read(&path).unwrap();
        let mut bad = [good; 3];
        bad[0].player.position[0] = f32::NAN;
        bad[1].camera.pitch = f32::INFINITY;
        bad[2].stats.play_time = f64::NAN;
        for frame in bad {
            assert!(frame.save(&dir, slot).is_err());
            assert_eq!(std::fs::read(&path).unwrap(), original);
            assert_eq!(SaveData::load(&dir, slot).unwrap(), good);
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn an_oversized_version_cannot_wrap_to_a_legacy_save() {
        assert!(SaveData::from_json(r#"{"version":4294967297}"#).is_err());
    }

    #[test]
    fn an_overflowing_camera_cannot_enter_the_game() {
        let mut value = serde_json::to_value(sample()).unwrap();
        value["camera"]["yaw"] = json!(1e80);
        assert!(SaveData::from_json(&value.to_string()).is_err());
    }

    #[test]
    fn a_quicksave_from_a_newer_build_stays_intact() {
        let dir = temp_dir("future");
        std::fs::create_dir_all(&dir).unwrap();
        let slot = SaveSlot::Quick;
        let path = dir.join(slot.file_name());
        let future = br#"{"version":99,"level":"chapter 3"}"#;
        std::fs::write(&path, future).unwrap();
        assert!(matches!(sample().save(&dir, slot), Err(FileError::TooNew { found: 99, .. })));
        assert_eq!(std::fs::read(path).unwrap(), future);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn round_trip_through_a_file_in_each_slot() {
        let dir = temp_dir("slots");
        let data = sample();
        for slot in [SaveSlot::Quick, SaveSlot::Numbered(3)] {
            assert!(!SaveData::exists(&dir, slot));
            data.save(&dir, slot).unwrap();
            assert!(SaveData::exists(&dir, slot));
            assert_eq!(SaveData::load(&dir, slot).unwrap(), data);
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn file_says_its_version() {
        let value: Value = serde_json::from_str(&sample().to_json()).unwrap();
        assert_eq!(value["version"], SAVE_VERSION);
    }

    #[test]
    fn version_one_files_upgrade() {
        let old = r#"{ "version": 1, "position": [4.0, 1.0, -2.0], "yaw": 1.25, "play_time": 60.0 }"#;
        let data = SaveData::from_json(old).unwrap();
        assert_eq!(data.version, SAVE_VERSION);
        assert_eq!(data.player.position, [4.0, 1.0, -2.0]);
        assert_eq!(data.player.yaw, 1.25);
        assert_eq!(data.stats.play_time, 60.0);
        assert_eq!(data.stats.jumps, 0);
        assert_eq!(data.camera, CameraSave::default());
    }

    #[test]
    fn newer_files_are_refused() {
        let err = SaveData::from_json(r#"{"version": 3}"#).unwrap_err();
        assert!(matches!(err, FileError::TooNew { found: 3, supported: 2 }));
    }

    #[test]
    fn garbage_is_refused_with_a_reason() {
        for bad in ["", "nope", "{}", r#"{"version":0}"#, r#"{"version":2,"player":5}"#] {
            assert!(SaveData::from_json(bad).is_err(), "accepted: {bad}");
        }
    }

    #[test]
    fn missing_file_is_an_io_error() {
        let err = SaveData::load(&temp_dir("none"), SaveSlot::Quick).unwrap_err();
        assert!(matches!(err, FileError::Io(_)));
    }

    #[test]
    fn nan_position_is_refused() {
        let text = r#"{"version":2,"player":{"position":[1.0,2.0,3.0],"yaw":0.0},"camera":{"yaw":0.0,"pitch":0.0},"stats":{"play_time":0.0,"jumps":0}}"#;
        assert!(SaveData::from_json(text).is_ok());
        let mut data = sample();
        data.player.position[1] = f32::NAN;
        // serde_json writes NaN as null, which no longer parses as a number.
        assert!(SaveData::from_json(&data.to_json()).is_err());
    }
}
