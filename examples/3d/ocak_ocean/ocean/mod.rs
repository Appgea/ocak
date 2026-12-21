//! Ocak ocean: an FFT sea (Tessendorf 2001) with three cascades, drawn on a camera-projected grid.
//!
//! Use: add `OceanPlugin::default()`, change `OceanSettings` whenever you like, and ask
//! `Ocean::height_at(x, z, t)` for the water height (for boats and swimmers).
//!
//! - `spectrum`: JONSWAP waves from wind and fetch, same seed same sea.
//! - `gpu`: compute passes (spectrum, FFT, foam, mips) into two texture arrays.
//! - `cpu`: the long waves again on the CPU, matching the GPU, for gameplay.
//! - `material`: the projected grid mesh and the surface material.

pub mod cpu;
pub mod gpu;
pub mod material;
pub mod spectrum;

use bevy::{
    camera::visibility::NoFrustumCulling,
    pbr::MaterialPlugin,
    prelude::*,
};
use cpu::{OceanCpu, SpectrumData};
use gpu::{make_textures, OceanFrame, OceanGpuPlugin};
use material::{OceanExt, OceanMaterial, OceanShaderParams};
use spectrum::{SpectrumKey, CASCADES};
use std::sync::Arc;

/// All the knobs. Change them at any time. Wave shape changes make the spectrum again (about
/// 40 ms), colour changes are free.
#[derive(Resource, Clone, Debug)]
pub struct OceanSettings {
    pub seed: u32,
    /// Wind 10 m above the sea, m/s. 4 calm, 10 fresh, 20 storm.
    pub wind_speed: f32,
    /// Direction the waves travel to, degrees around Y (0 = +X, 90 = +Z).
    pub wind_dir_deg: f32,
    /// Open water the wind has crossed, metres.
    pub fetch: f32,
    /// 0 = waves fan out wide, 1 = narrow.
    pub focus: f32,
    /// 1 = physical height.
    pub amplitude: f32,
    /// Water depth for the dispersion relation, metres.
    pub depth: f32,
    /// Tile size of each cascade in metres.
    pub lengths: [f32; CASCADES],
    /// How strongly the water bunches toward crests. 0 = round hills, 1 = sharp crests.
    pub choppiness: f32,
    /// Simulation time in seconds. You set it, so the sea is deterministic.
    pub time: f32,
    /// False freezes the compute passes.
    pub run: bool,

    pub sea_level: f32,
    pub planet_radius: f32,
    pub max_distance: f32,
    pub grid_cells: UVec2,

    pub foam_threshold: f32,
    pub foam_gain: f32,
    pub foam_decay: f32,
    pub foam_strength: f32,
    pub foam_brightness: f32,
    pub foam_detail_scale: f32,
    pub shore_foam_width: f32,
    /// Use the `OceanSeaFloor` map, if there is one.
    pub sea_floor: bool,

    pub deep_color: Vec3,
    pub shallow_color: Vec3,
    /// Light lost per metre of water, per colour. Red goes first.
    pub absorption: Vec3,
    pub sss_strength: f32,
    pub sss_power: f32,
    pub min_roughness: f32,
}

impl Default for OceanSettings {
    fn default() -> Self {
        Self {
            seed: 7,
            wind_speed: 9.0,
            wind_dir_deg: 35.0,
            fetch: 120_000.0,
            focus: 0.6,
            amplitude: 1.0,
            depth: 400.0,
            lengths: [640.0, 160.0, 40.0],
            choppiness: 1.0,
            time: 0.0,
            run: true,
            sea_level: 0.0,
            planet_radius: 6_360_000.0,
            max_distance: 60_000.0,
            grid_cells: UVec2::new(480, 270),
            foam_threshold: 0.7,
            foam_gain: 4.0,
            foam_decay: 0.7,
            foam_strength: 1.0,
            foam_brightness: 1.0,
            foam_detail_scale: 0.35,
            shore_foam_width: 2.6,
            sea_floor: false,
            deep_color: Vec3::new(0.008, 0.045, 0.06),
            shallow_color: Vec3::new(0.12, 0.42, 0.40),
            absorption: Vec3::new(0.45, 0.075, 0.04),
            sss_strength: 1.0,
            sss_power: 5.0,
            min_roughness: 0.02,
        }
    }
}

impl OceanSettings {
    pub fn key(&self) -> SpectrumKey {
        SpectrumKey {
            seed: self.seed,
            wind_speed: self.wind_speed,
            wind_dir_deg: self.wind_dir_deg,
            fetch: self.fetch,
            focus: self.focus,
            amplitude: self.amplitude,
            depth: self.depth,
            lengths: self.lengths,
        }
    }
}

/// An optional sea floor, so shallow water turns turquoise, waves flatten and foam lines the shore.
#[derive(Resource, Clone)]
pub struct OceanSeaFloor {
    pub origin: Vec2,
    pub extent: Vec2,
    pub image: Handle<Image>,
}

/// CPU access to the sea. `height_at` matches the GPU surface for waves longer than a few metres.
#[derive(Resource)]
pub struct Ocean {
    cpu: OceanCpu,
    time: f32,
    sea_level: f32,
}

impl Ocean {
    /// World Y of the water surface at (x, z) at time `t`. Moves the CPU copy to `t` if needed,
    /// so ask for the same `t` for all the points in a frame.
    pub fn height_at(&mut self, x: f32, z: f32, t: f32) -> f32 {
        self.set_time(t);
        self.sea_level + self.cpu.height_at(x, z)
    }

    /// Unit surface normal at (x, z) at time `t`.
    pub fn normal_at(&mut self, x: f32, z: f32, t: f32) -> Vec3 {
        self.set_time(t);
        self.cpu.normal_at(x, z, 0.75)
    }

    fn set_time(&mut self, t: f32) {
        if self.time.is_nan() || (t - self.time).abs() > 1e-5 {
            self.cpu.update(t);
            self.time = t;
        }
    }
}

/// The two simulation textures, for tools and tests (readback). Layer = cascade.
#[derive(Resource, Clone)]
pub struct OceanTextures {
    pub disp: Handle<Image>,
    pub slope: Handle<Image>,
}

#[derive(Resource)]
struct OceanState {
    data: Arc<SpectrumData>,
    key: SpectrumKey,
    disp: Handle<Image>,
    slope: Handle<Image>,
    material: Handle<OceanMaterial>,
    foam: Handle<Image>,
    next_generation: u32,
}

#[derive(Default)]
pub struct OceanPlugin {
    pub settings: OceanSettings,
}

impl Plugin for OceanPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins((OceanGpuPlugin, MaterialPlugin::<OceanMaterial>::default()))
            .insert_resource(self.settings.clone())
            .add_systems(Startup, setup_ocean)
            .add_systems(PostUpdate, (update_spectrum, update_frame, update_material).chain());
    }
}

fn setup_ocean(
    mut commands: Commands,
    settings: Res<OceanSettings>,
    sea_floor: Option<Res<OceanSeaFloor>>,
    mut images: ResMut<Assets<Image>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<OceanMaterial>>,
) {
    let key = settings.key();
    let data = SpectrumData::new(key, 1);
    let (disp, slope) = make_textures(&mut images);
    let foam = images.add(material::foam_texture());
    let bed = match &sea_floor {
        Some(f) => f.image.clone(),
        None => images.add(material::bed_texture(2, Vec2::ZERO, Vec2::ONE, |_, _| -1000.0)),
    };
    let mesh = meshes.add(material::projected_grid(settings.grid_cells));
    let base = StandardMaterial {
        base_color: Color::srgb(0.02, 0.08, 0.1),
        perceptual_roughness: 0.1,
        reflectance: 0.35,
        double_sided: true,
        cull_mode: None,
        fog_enabled: true,
        ..default()
    };
    let material = materials.add(OceanMaterial {
        base,
        extension: OceanExt {
            params: OceanShaderParams::default(),
            disp: disp.clone(),
            slope: slope.clone(),
            foam: foam.clone(),
            bed,
        },
    });
    commands.spawn((
        Name::new("Ocean"),
        Mesh3d(mesh),
        MeshMaterial3d(material.clone()),
        Transform::default(),
        NoFrustumCulling,
    ));
    commands.insert_resource(Ocean {
        cpu: OceanCpu::new(data.clone(), &[128, 128], settings.choppiness),
        time: f32::NAN,
        sea_level: settings.sea_level,
    });
    commands.insert_resource(OceanTextures {
        disp: disp.clone(),
        slope: slope.clone(),
    });
    commands.insert_resource(OceanState {
        data,
        key,
        disp,
        slope,
        material,
        foam,
        next_generation: 2,
    });
}

fn update_spectrum(
    settings: Res<OceanSettings>,
    mut state: ResMut<OceanState>,
    mut ocean: ResMut<Ocean>,
) {
    let key = settings.key();
    if key != state.key {
        state.data = SpectrumData::new(key, state.next_generation);
        state.next_generation += 1;
        state.key = key;
        ocean.cpu.set_data(state.data.clone());
        ocean.time = f32::NAN;
    }
    ocean.cpu.set_choppiness(settings.choppiness);
    ocean.sea_level = settings.sea_level;
}

fn update_frame(mut commands: Commands, settings: Res<OceanSettings>, state: Res<OceanState>) {
    // Longer cascades hold bigger waves and can bunch harder. Small chop is calmer.
    let c = settings.choppiness;
    commands.insert_resource(OceanFrame {
        data: state.data.clone(),
        choppiness: [c, c * 0.9, c * 0.7],
        time: settings.time,
        foam_threshold: settings.foam_threshold,
        foam_gain: settings.foam_gain,
        foam_decay: settings.foam_decay,
        disp: state.disp.clone(),
        slope: state.slope.clone(),
        run: settings.run,
    });
}

fn update_material(
    settings: Res<OceanSettings>,
    state: Res<OceanState>,
    sea_floor: Option<Res<OceanSeaFloor>>,
    mut materials: ResMut<Assets<OceanMaterial>>,
) {
    let Some(mut mat) = materials.get_mut(&state.material) else {
        return;
    };
    let s = &*settings;
    let swh = spectrum::significant_height(&state.key).max(0.2);
    let wind = s.wind_dir_deg.to_radians();
    let (bed_origin, bed_extent, bed_on) = match &sea_floor {
        Some(f) => (f.origin, f.extent, if s.sea_floor { 1.0 } else { 0.0 }),
        None => (Vec2::ZERO, Vec2::ONE, 0.0),
    };
    let ndc_step = 2.0 * (1.0 + 2.0 * material::MARGIN_Y) / s.grid_cells.y as f32;
    mat.extension.params = OceanShaderParams {
        lengths: Vec4::new(s.lengths[0], s.lengths[1], s.lengths[2], s.planet_radius),
        view: Vec4::new(s.sea_level, s.max_distance, ndc_step, s.time),
        water_deep: s.deep_color.extend(s.sss_strength),
        water_shallow: s.shallow_color.extend(s.foam_brightness),
        absorb: s.absorption.extend(swh),
        bed: Vec4::new(bed_origin.x, bed_origin.y, bed_extent.x, bed_extent.y),
        misc: Vec4::new(bed_on, s.shore_foam_width, s.foam_detail_scale, s.sss_power),
        wind: Vec4::new(wind.cos(), wind.sin(), s.foam_strength, s.min_roughness),
        grid: Vec4::new(ndc_step, material::NDC_LO, material::NDC_HI, 1.8),
    };
    let _ = &state.foam;
}
