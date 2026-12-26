//! Audio mix: master, music and effects volume, plus tiny generated sounds so a new game has something to hear.
//!
//! Master scales everything through Bevy's `GlobalVolume`. Music and effects are buses: a sound
//! tagged with an [`AudioBus`] follows that bus's slider, live, while it plays.

use std::sync::Arc;

use bevy::audio::{AudioSink, AudioSinkPlayback, AudioSource, SpatialAudioSink, Volume};
use bevy::prelude::*;

use crate::settings::Settings;

/// Which slider a playing sound follows.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioBus {
    /// Background music.
    Music,
    /// Short effects.
    Sfx,
}

/// The volume of each bus, from the settings.
pub fn bus_volume(settings: &Settings, bus: AudioBus) -> f32 {
    match bus {
        AudioBus::Music => settings.music,
        AudioBus::Sfx => settings.sfx,
    }
}

/// Playback settings for a new sound on a bus: starts at the bus volume.
pub fn playback(settings: &Settings, bus: AudioBus, looping: bool) -> PlaybackSettings {
    let base = if looping { PlaybackSettings::LOOP } else { PlaybackSettings::DESPAWN };
    base.with_volume(Volume::Linear(bus_volume(settings, bus)))
}

/// Push the settings to the sound system. Runs when the settings change.
pub fn apply_mix(
    settings: Res<Settings>,
    mut global: ResMut<GlobalVolume>,
    mut sounds: Query<(
        &AudioBus,
        Option<&mut PlaybackSettings>,
        Option<&mut AudioSink>,
        Option<&mut SpatialAudioSink>,
    )>,
) {
    if !settings.is_changed() {
        return;
    }
    global.volume = Volume::Linear(settings.master);
    for (bus, playback, sink, spatial) in &mut sounds {
        let volume = Volume::Linear(bus_volume(&settings, *bus));
        // New and restarted sinks get the master multiplier when the asset starts.
        if let Some(mut settings) = playback && settings.volume != volume {
            settings.volume = volume;
        }
        let live = volume * global.volume;
        if let Some(mut sink) = sink {
            sink.set_volume(live);
        }
        if let Some(mut sink) = spatial {
            sink.set_volume(live);
        }
    }
}

/// Encode mono 16 bit samples as a WAV file in memory.
pub fn wav_bytes(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for s in samples {
        out.extend_from_slice(&((s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16).to_le_bytes());
    }
    out
}

const RATE: u32 = 22_050;

/// A short pitched blip that falls in pitch. Higher `from_hz` is a lighter sound.
pub fn blip(from_hz: f32, to_hz: f32, seconds: f32, gain: f32) -> AudioSource {
    let count = (seconds * RATE as f32) as usize;
    let mut phase = 0.0_f32;
    let samples: Vec<f32> = (0..count)
        .map(|i| {
            let t = i as f32 / count as f32;
            let hz = from_hz + (to_hz - from_hz) * t;
            phase += core::f32::consts::TAU * hz / RATE as f32;
            let envelope = (1.0 - t).powi(2) * (t * 40.0).min(1.0);
            phase.sin() * envelope * gain
        })
        .collect();
    AudioSource { bytes: Arc::from(wav_bytes(&samples, RATE)) }
}

/// A soft looping chord. Every tone fits a whole number of cycles in the loop, so there is no click at the seam.
pub fn drone(seconds: u32, gain: f32) -> AudioSource {
    let count = (seconds * RATE) as usize;
    let tones = [(110.0_f32, 1.0_f32), (164.5, 0.6), (220.0, 0.5), (277.0, 0.25)];
    let samples: Vec<f32> = (0..count)
        .map(|i| {
            let t = i as f32 / RATE as f32;
            let mut v = 0.0;
            for (hz, amp) in tones {
                // Snap to whole cycles per loop.
                let hz = (hz * seconds as f32).round() / seconds as f32;
                v += (core::f32::consts::TAU * hz * t).sin() * amp;
            }
            let swell = 0.75 + 0.25 * (core::f32::consts::TAU * t / seconds as f32).sin();
            v / 2.35 * swell * gain
        })
        .collect();
    AudioSource { bytes: Arc::from(wav_bytes(&samples, RATE)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_header_is_valid() {
        let wav = wav_bytes(&[0.0, 0.5, -0.5, 1.0], 22_050);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..16], b"WAVEfmt ");
        assert_eq!(wav.len(), 44 + 8);
        assert_eq!(u32::from_le_bytes(wav[4..8].try_into().unwrap()), 36 + 8);
        assert_eq!(u32::from_le_bytes(wav[40..44].try_into().unwrap()), 8);
        // Samples are at bytes 44.., two bytes each: 0.0, 0.5, -0.5, 1.0.
        assert_eq!(i16::from_le_bytes(wav[46..48].try_into().unwrap()), 16383);
        assert_eq!(i16::from_le_bytes(wav[48..50].try_into().unwrap()), -16383);
        assert_eq!(i16::from_le_bytes(wav[50..52].try_into().unwrap()), i16::MAX);
    }

    #[test]
    fn bus_volume_follows_the_setting() {
        let s = Settings { music: 0.25, sfx: 0.75, ..Default::default() };
        assert_eq!(bus_volume(&s, AudioBus::Music), 0.25);
        assert_eq!(bus_volume(&s, AudioBus::Sfx), 0.75);
    }

    #[test]
    fn changing_the_mix_before_the_sound_loads_applies_master_once() {
        let settings = Settings { master: 0.5, music: 0.25, sfx: 0.75, ..default() };
        let mut app = App::new();
        app.init_resource::<GlobalVolume>().add_systems(Update, apply_mix);
        let music = app.world_mut().spawn((AudioBus::Music, playback(&settings, AudioBus::Music, true))).id();
        let effect = app.world_mut().spawn((AudioBus::Sfx, playback(&settings, AudioBus::Sfx, false))).id();
        app.insert_resource(settings);
        app.update();
        let mut changed = app.world_mut().resource_mut::<Settings>();
        changed.master = 0.25;
        changed.music = 0.75;
        changed.sfx = 0.5;
        app.update();
        let volume = |id| {
            let sound = app.world().get::<PlaybackSettings>(id).unwrap();
            (sound.volume * app.world().resource::<GlobalVolume>().volume).to_linear()
        };
        assert_eq!(volume(music), 0.1875);
        assert_eq!(volume(effect), 0.125);
    }

    #[test]
    fn blip_is_short_and_silent_at_the_end() {
        let sound = blip(600.0, 200.0, 0.1, 0.5);
        assert_eq!(sound.bytes.len(), 44 + (0.1 * RATE as f32) as usize * 2);
        let last = i16::from_le_bytes(sound.bytes[sound.bytes.len() - 2..].try_into().unwrap());
        assert!(last.abs() < 100, "fades out: {last}");
    }

    #[test]
    fn drone_loops_without_a_click() {
        let sound = drone(4, 0.5);
        let n = (sound.bytes.len() - 44) / 2;
        let at = |i: usize| i16::from_le_bytes([sound.bytes[44 + i * 2], sound.bytes[45 + i * 2]]) as f32;
        let jump = (at(0) - at(n - 1)).abs();
        let biggest_step = (1..n).map(|i| (at(i) - at(i - 1)).abs()).fold(0.0, f32::max);
        assert!(jump <= biggest_step, "seam jump {jump} vs biggest step inside the loop {biggest_step}");
    }
}
