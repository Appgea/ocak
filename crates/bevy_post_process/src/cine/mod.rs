//! A physical, cinematic camera.
//!
//! [`OcakCineCamera`] describes a camera the way a film crew does: sensor size, focal length in
//! millimeters, aperture as an f-stop, shutter speed, ISO and focus distance. Each setting drives
//! the matching effect, so shots read like film:
//!
//! * focal length and sensor size set the field of view,
//! * aperture sets the bokeh size, and with shutter and ISO the exposure,
//!   `EV100 = log2(N² / t · 100 / S)`,
//! * shutter speed sets motion blur length,
//! * ISO sets film grain,
//! * focus can follow a target entity or the center of the frame, smoothed like a focus puller,
//! * the lens adds blade shaped bokeh, cat's-eye bokeh toward the edge, anamorphic squeeze,
//!   chromatic aberration and vignetting that fade as the lens stops down.
//!
//! Exposure is either `Manual`, straight from the numbers, or `Auto`, a histogram meter with a
//! metering mask and EV compensation.
//!
//! ```
//! # use bevy_post_process::cine::*;
//! # use bevy_ecs::prelude::*;
//! # fn setup(mut commands: Commands) {
//! commands.spawn(OcakCineCamera {
//!     focal_length_mm: 85.0,
//!     aperture: 1.4,
//!     shutter_speed_s: 1.0 / 48.0,
//!     iso: 400.0,
//!     ..Default::default()
//! });
//! # }
//! ```
//!
//! Add [`OcakCineCameraPlugin`] to the app. It is not part of `PostProcessPlugin`, so cameras that
//! do not use it cost nothing.

mod math;

pub use math::*;

use bevy_app::{App, Plugin, PostUpdate};
use bevy_asset::{Assets, Handle, RenderAssetUsages};
use bevy_camera::{
    CameraUpdateSystems, Camera3d, Exposure, Hdr, PerspectiveProjection, Projection,
};
use bevy_color::Color;
use bevy_curve::cubic_splines::LinearSpline;
use bevy_ecs::{
    component::Component,
    entity::Entity,
    query::With,
    reflect::ReflectComponent,
    resource::Resource,
    schedule::IntoScheduleConfigs,
    system::{Commands, Local, Query, Res, ResMut},
};
use bevy_image::Image;
use bevy_math::{ops, Vec2};
use bevy_reflect::{std_traits::ReflectDefault, Reflect};
use bevy_render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use bevy_time::Time;
use bevy_transform::{components::GlobalTransform, TransformSystems};

use crate::{
    auto_exposure::{AutoExposure, AutoExposureCompensationCurve, AutoExposurePlugin},
    dof::{DepthOfField, DepthOfFieldMode},
    effect_stack::{ChromaticAberration, FilmGrain, Vignette},
    motion_blur::MotionBlur,
};

/// Adds [`OcakCineCamera`] support: it drives field of view, exposure, depth of field, motion
/// blur, grain and lens faults from physical camera settings.
///
/// Requires the post process plugins to be present (`DefaultPlugins` has them).
#[derive(Default)]
pub struct OcakCineCameraPlugin;

impl Plugin for OcakCineCameraPlugin {
    fn build(&self, app: &mut App) {
        // Auto exposure is not part of `PostProcessPlugin`, so bring it along.
        if !app.is_plugin_added::<AutoExposurePlugin>() {
            app.add_plugins(AutoExposurePlugin);
        }

        app.register_type::<OcakCineCamera>()
            .init_resource::<CineMeteringMasks>()
            .add_systems(
                PostUpdate,
                (
                    update_manual_and_target_focus,
                    #[cfg(feature = "cine_raycast")]
                    update_center_ray_focus,
                    apply_cine_camera,
                )
                    .chain()
                    .after(TransformSystems::Propagate)
                    .before(CameraUpdateSystems),
            );
    }
}

/// How the lens finds its focus distance.
#[derive(Reflect, Clone, Copy, PartialEq, Debug)]
#[reflect(Default, Clone, PartialEq)]
pub enum CineFocus {
    /// Use [`OcakCineCamera::focus_distance_m`] as it is. Animate it for a rack focus.
    Manual,
    /// Focus on an entity. The distance is measured along the view direction to its origin.
    Target(Entity),
    /// Focus on whatever mesh is under the center of the frame, up to `max_distance_m`.
    ///
    /// Needs the `mesh_picking` feature. Without it the focus stays where it was.
    CenterRay {
        /// Rays that hit nothing within this distance keep the last focus.
        max_distance_m: f32,
    },
}

impl Default for CineFocus {
    fn default() -> Self {
        CineFocus::Manual
    }
}

/// Where the auto exposure meter looks.
#[derive(Reflect, Clone, Default, PartialEq, Debug)]
#[reflect(Default, Clone, PartialEq)]
pub enum CineMetering {
    /// The whole frame counts the same.
    #[default]
    Average,
    /// The center counts the most and the weight falls off toward the edges.
    CenterWeighted,
    /// Only a small disc in the center counts.
    Spot,
    /// Your own mask. Only the red channel is read, white counts, black is ignored.
    Custom(Handle<Image>),
}

/// How the camera chooses its exposure.
#[derive(Reflect, Clone, Copy, Default, PartialEq, Debug)]
#[reflect(Default, Clone, PartialEq)]
pub enum CineExposure {
    /// Exposure comes straight from aperture, shutter speed, ISO and EV compensation.
    ///
    /// `EV100 = log2(N² / t · 100 / S) − compensation`. The image gets darker as you close the
    /// aperture, just like a real camera.
    #[default]
    Manual,
    /// A histogram meter adapts the exposure over time, on top of the physical setting. Aperture,
    /// shutter and ISO still shape depth of field, motion blur and grain, but the brightness
    /// follows the meter, like a camera in aperture or shutter priority mode.
    Auto,
}

/// Lens character: the shape of out of focus highlights, and the faults a real lens has.
///
/// Every part is optional. Set a strength to `0.0` to turn it off.
#[derive(Reflect, Clone, Debug)]
#[reflect(Default, Clone)]
pub struct CineLens {
    /// How out of focus areas are drawn. [`DepthOfFieldMode::Polygon`] is the only mode that
    /// honors blade count, cat's-eye and anamorphic squeeze.
    pub bokeh: DepthOfFieldMode,
    /// Number of aperture blades. `0` is a perfect circle. Real lenses have 5 to 11.
    pub blade_count: u32,
    /// Rotation of the aperture in radians.
    pub blade_rotation: f32,
    /// How much the frame edge clips the bokeh into a lemon shape. `0.0` is off, `0.5` is a
    /// normal fast lens, `1.0` is strong.
    pub cats_eye: f32,
    /// Anamorphic squeeze. `1.0` is a normal spherical lens. `2.0` is a 2x anamorphic cinema lens:
    /// bokeh becomes twice as tall as it is wide, and the horizontal view is twice as wide.
    pub anamorphic_squeeze: f32,
    /// The biggest blur, in pixels, the depth of field pass will draw.
    pub max_blur_px: f32,
    /// Chromatic aberration strength. `1.0` is the subtle default look, `0.0` is off. Fades as the
    /// lens stops down.
    pub chromatic_aberration: f32,
    /// Vignette strength. `1.0` is the subtle default look, `0.0` is off. Fades as the lens stops
    /// down.
    pub vignette: f32,
    /// Film grain strength. `1.0` follows the ISO, `0.0` is off.
    pub grain: f32,
    /// Grain size in pixels.
    pub grain_size: f32,
}

impl Default for CineLens {
    fn default() -> Self {
        Self {
            bokeh: DepthOfFieldMode::Polygon,
            blade_count: 7,
            blade_rotation: 0.0,
            cats_eye: 0.5,
            anamorphic_squeeze: 1.0,
            max_blur_px: 96.0,
            chromatic_aberration: 1.0,
            vignette: 1.0,
            grain: 1.0,
            grain_size: 1.0,
        }
    }
}

impl CineLens {
    /// A lens with no faults and a plain circle for bokeh.
    pub fn clean() -> Self {
        Self {
            blade_count: 0,
            cats_eye: 0.0,
            chromatic_aberration: 0.0,
            vignette: 0.0,
            grain: 0.0,
            ..Default::default()
        }
    }
}

/// A physical camera. Put it on an entity in place of a bare `Camera3d`.
///
/// Fields are in the units a photographer uses: millimeters, f-stops, seconds, ISO and meters.
/// The plugin writes `Projection`, `Exposure`, `DepthOfField`, `MotionBlur`, `AutoExposure`,
/// `Vignette`, `ChromaticAberration` and `FilmGrain` on the same entity every frame, so do not
/// change those by hand. Change this component instead.
#[derive(Component, Reflect, Clone, Debug)]
#[reflect(Component, Default, Clone)]
#[require(
    Camera3d,
    Hdr,
    Exposure,
    DepthOfField,
    Vignette,
    ChromaticAberration,
    FilmGrain
)]
pub struct OcakCineCamera {
    /// Width of the sensor in millimeters. The default, 36 mm, is full frame.
    ///
    /// The horizontal field of view comes from this and the focal length. The vertical field of
    /// view follows from the aspect ratio the camera renders at.
    pub sensor_width_mm: f32,
    /// Focal length in millimeters. 24 is wide, 50 is normal, 85 is a portrait lens.
    pub focal_length_mm: f32,
    /// Aperture as an f-number. Smaller is more light and more blur.
    pub aperture: f32,
    /// Exposure time in seconds. `1.0 / 48.0` is a 180 degree shutter at 24 fps.
    pub shutter_speed_s: f32,
    /// Sensor sensitivity. Higher is brighter and grainier.
    pub iso: f32,
    /// Exposure compensation in stops. `+1.0` makes the image one stop brighter.
    pub ev_compensation: f32,
    /// How exposure is chosen.
    pub exposure: CineExposure,
    /// Where the meter looks, in `Auto` exposure.
    pub metering: CineMetering,
    /// How fast `Auto` exposure brightens, in stops per second.
    pub adapt_speed_up: f32,
    /// How fast `Auto` exposure darkens, in stops per second.
    pub adapt_speed_down: f32,
    /// How focus is chosen.
    pub focus: CineFocus,
    /// The focus distance in meters. With `Manual` focus you set it. With autofocus the plugin
    /// writes it, so you can read what the lens is doing.
    pub focus_distance_m: f32,
    /// How fast autofocus pulls, in 1/s. `4.0` takes about half a second. `0.0` snaps.
    pub autofocus_speed: f32,
    /// Blur moving things for the length of the shutter time.
    pub motion_blur: bool,
    /// Samples per direction for motion blur.
    pub motion_blur_samples: u32,
    /// Largest shutter fraction the motion blur pass is allowed. `1.0` blurs by at most the motion
    /// of one frame. Raise it to blur long exposures at a high frame rate.
    pub max_shutter_fraction: f32,
    /// Lens character.
    pub lens: CineLens,
    /// Objects farther than this are treated as being this far, for depth of field. It keeps the sky
    /// from being infinitely out of focus.
    pub max_depth_m: f32,
}

impl Default for OcakCineCamera {
    fn default() -> Self {
        Self {
            sensor_width_mm: 36.0,
            focal_length_mm: 35.0,
            aperture: 2.8,
            shutter_speed_s: 1.0 / 48.0,
            iso: 100.0,
            ev_compensation: 0.0,
            exposure: CineExposure::Manual,
            metering: CineMetering::Average,
            adapt_speed_up: 3.0,
            adapt_speed_down: 1.0,
            focus: CineFocus::Manual,
            focus_distance_m: 5.0,
            autofocus_speed: 4.0,
            motion_blur: true,
            motion_blur_samples: 6,
            max_shutter_fraction: 4.0,
            lens: CineLens::default(),
            max_depth_m: 5000.0,
        }
    }
}

impl OcakCineCamera {
    /// The EV100 the physical settings give, before compensation:
    /// `log2(N² / t · 100 / S)`.
    pub fn ev100(&self) -> f32 {
        ev100(self.aperture, self.shutter_speed_s, self.iso)
    }

    /// The EV100 that is handed to the renderer: the physical value minus the compensation.
    pub fn exposure_ev100(&self) -> f32 {
        self.ev100() - self.ev_compensation
    }

    /// The width of the sensor that is really seen, in millimeters. An anamorphic lens sees
    /// `squeeze` times more width than its focal length alone says.
    pub fn effective_sensor_width_mm(&self) -> f32 {
        self.sensor_width_mm * self.lens.anamorphic_squeeze.max(0.1)
    }

    /// The horizontal field of view in radians.
    pub fn horizontal_fov(&self) -> f32 {
        fov_from_focal_length(self.effective_sensor_width_mm(), self.focal_length_mm)
    }

    /// The vertical field of view in radians at `aspect_ratio` (width over height).
    pub fn vertical_fov(&self, aspect_ratio: f32) -> f32 {
        fov_from_focal_length(
            self.effective_sensor_width_mm() / aspect_ratio.max(1e-3),
            self.focal_length_mm,
        )
    }

    /// The near and far limits, in meters, of what is acceptably sharp, for a circle of confusion
    /// of 1/1500 of the sensor width (0.024 mm for full frame).
    pub fn depth_of_field_limits_m(&self) -> (f32, f32) {
        depth_of_field_limits_m(
            self.focal_length_mm,
            self.aperture,
            self.focus_distance_m,
            self.sensor_width_mm / 1500.0,
        )
    }
}

/// The metering mask images, made once and shared by every camera.
#[derive(Resource, Default)]
pub struct CineMeteringMasks {
    average: Option<Handle<Image>>,
    center_weighted: Option<Handle<Image>>,
    spot: Option<Handle<Image>>,
}

impl CineMeteringMasks {
    fn handle_for(&mut self, metering: &CineMetering, images: &mut Assets<Image>) -> Handle<Image> {
        match metering {
            CineMetering::Custom(handle) => handle.clone(),
            CineMetering::Average => self
                .average
                .get_or_insert_with(|| images.add(make_mask(|_| 1.0)))
                .clone(),
            CineMetering::CenterWeighted => self
                .center_weighted
                .get_or_insert_with(|| {
                    images.add(make_mask(|d| {
                        // A smooth bell, 1.0 in the middle and about 0.1 at the corners.
                        ops::exp(-3.0 * d * d)
                    }))
                })
                .clone(),
            CineMetering::Spot => self
                .spot
                .get_or_insert_with(|| {
                    images.add(make_mask(|d| {
                        if d < 0.12 {
                            1.0
                        } else if d < 0.16 {
                            (0.16 - d) / 0.04
                        } else {
                            0.0
                        }
                    }))
                })
                .clone(),
        }
    }
}

/// The size, in pixels, of the generated metering masks.
pub const METERING_MASK_SIZE: (u32, u32) = (64, 36);

/// Builds a grayscale metering mask. `weight` gets the distance from the center of the frame, in
/// units of half the frame height.
fn make_mask(weight: impl Fn(f32) -> f32) -> Image {
    let (w, h) = METERING_MASK_SIZE;
    let mut data = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let nx = ((x as f32 + 0.5) / w as f32 - 0.5) * 2.0 * (w as f32 / h as f32);
            let ny = ((y as f32 + 0.5) / h as f32 - 0.5) * 2.0;
            let d = ops::sqrt(nx * nx + ny * ny) / (w as f32 / h as f32);
            data.push((weight(d).clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        }
    }
    Image::new(
        Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::R8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    )
}

/// Remembers the auto exposure compensation asset made for a camera.
#[derive(Component)]
struct CineAutoExposureState {
    compensation: f32,
    curve: Handle<AutoExposureCompensationCurve>,
}

/// Follows manual focus and a target entity.
fn update_manual_and_target_focus(
    time: Res<Time>,
    mut cameras: Query<(&mut OcakCineCamera, &GlobalTransform)>,
    targets: Query<&GlobalTransform>,
) {
    let dt = time.delta_secs();
    for (mut camera, transform) in &mut cameras {
        let CineFocus::Target(entity) = camera.focus else {
            continue;
        };
        let Ok(target) = targets.get(entity) else {
            continue;
        };
        // The focus plane is flat: measure along the view direction, not as the crow flies.
        let depth = (target.translation() - transform.translation()).dot(*transform.forward());
        if depth > 0.01 {
            let next = smooth_focus(camera.focus_distance_m, depth, camera.autofocus_speed, dt);
            camera.focus_distance_m = next;
        }
    }
}

/// Follows what is under the center of the frame.
#[cfg(feature = "cine_raycast")]
fn update_center_ray_focus(
    time: Res<Time>,
    mut ray_cast: bevy_picking::mesh_picking::ray_cast::MeshRayCast,
    mut cameras: Query<(&mut OcakCineCamera, &GlobalTransform)>,
) {
    use bevy_shape::Ray3d;
    use bevy_picking::mesh_picking::ray_cast::MeshRayCastSettings;

    let dt = time.delta_secs();
    for (mut camera, transform) in &mut cameras {
        let CineFocus::CenterRay { max_distance_m } = camera.focus else {
            continue;
        };
        let ray = Ray3d::new(transform.translation(), transform.forward());
        let settings = MeshRayCastSettings::default().always_early_exit();
        let Some((_, hit)) = ray_cast.cast_ray(ray, &settings).first() else {
            continue;
        };
        // The center ray runs along the view direction, so its length is already the depth.
        if hit.distance > 0.01 && hit.distance <= max_distance_m {
            let next = smooth_focus(
                camera.focus_distance_m,
                hit.distance,
                camera.autofocus_speed,
                dt,
            );
            camera.focus_distance_m = next;
        }
    }
}

/// Writes the physical settings into the effects that draw them.
fn apply_cine_camera(
    mut commands: Commands,
    time: Res<Time>,
    mut frame: Local<u32>,
    mut masks: ResMut<CineMeteringMasks>,
    mut images: ResMut<Assets<Image>>,
    mut curves: ResMut<Assets<AutoExposureCompensationCurve>>,
    mut cameras: Query<
        (
            Entity,
            &OcakCineCamera,
            &mut Projection,
            &mut Exposure,
            &mut DepthOfField,
            &mut Vignette,
            &mut ChromaticAberration,
            &mut FilmGrain,
            Option<&CineAutoExposureState>,
        ),
        With<Camera3d>,
    >,
) {
    *frame = frame.wrapping_add(1);
    let dt = time.delta_secs();
    let frame_dt = if dt > 1e-5 { dt } else { 1.0 / 60.0 };

    for (entity, cine, mut projection, mut exposure, mut dof, mut vignette, mut aberration, mut grain, auto_state) in
        &mut cameras
    {
        // Field of view. Use the aspect ratio the camera really renders at.
        if let Projection::Perspective(PerspectiveProjection {
            fov, aspect_ratio, ..
        }) = &mut *projection
        {
            let aspect = if aspect_ratio.is_finite() && *aspect_ratio > 0.1 {
                *aspect_ratio
            } else {
                16.0 / 9.0
            };
            *fov = cine.vertical_fov(aspect);

            // Depth of field works from the sensor height, so give it the one that matches.
            dof.sensor_height = cine.effective_sensor_width_mm() * 0.001 / aspect;
        }

        // Depth of field.
        dof.mode = cine.lens.bokeh;
        dof.focal_distance = cine.focus_distance_m.max(0.05);
        dof.aperture_f_stops = cine.aperture.max(0.5);
        dof.max_circle_of_confusion_diameter = cine.lens.max_blur_px;
        dof.max_depth = cine.max_depth_m;
        dof.blade_count = cine.lens.blade_count;
        dof.blade_rotation = cine.lens.blade_rotation;
        dof.anamorphic_squeeze = cine.lens.anamorphic_squeeze;
        dof.cats_eye = cine.lens.cats_eye;

        // Exposure.
        let ev100 = cine.exposure_ev100();
        if exposure.ev100 != ev100 {
            exposure.ev100 = ev100;
        }

        match cine.exposure {
            CineExposure::Manual => {
                if auto_state.is_some() {
                    commands
                        .entity(entity)
                        .remove::<(AutoExposure, CineAutoExposureState)>();
                }
            }
            CineExposure::Auto => {
                // With auto exposure the compensation goes into the meter, not into the physical
                // value, or it would be counted twice.
                exposure.ev100 = cine.ev100();
                let metering_mask = masks.handle_for(&cine.metering, &mut images);
                let (curve, compensation) = match auto_state {
                    Some(state) if state.compensation == cine.ev_compensation => {
                        (state.curve.clone(), state.compensation)
                    }
                    _ => {
                        // The meter drives the average luminance to 2^value. Aim for middle
                        // gray, 0.18, moved by the compensation.
                        let target = cine.ev_compensation + MIDDLE_GRAY_EV;
                        let spline = LinearSpline::new([
                            Vec2::new(-16.0, target),
                            Vec2::new(16.0, target),
                        ]);
                        let curve = curves.add(
                            AutoExposureCompensationCurve::from_curve(spline)
                                .expect("a flat line is a valid compensation curve"),
                        );
                        (curve, cine.ev_compensation)
                    }
                };
                commands.entity(entity).insert((
                    AutoExposure {
                        speed_brighten: cine.adapt_speed_up,
                        speed_darken: cine.adapt_speed_down,
                        metering_mask,
                        compensation_curve: curve.clone(),
                        ..Default::default()
                    },
                    CineAutoExposureState {
                        compensation,
                        curve,
                    },
                ));
            }
        }

        // Motion blur: the shutter is open for `shutter_speed_s` of a frame that lasts `frame_dt`.
        if cine.motion_blur {
            let fraction =
                shutter_fraction(cine.shutter_speed_s, frame_dt).clamp(0.0, cine.max_shutter_fraction);
            commands.entity(entity).insert(MotionBlur {
                shutter_angle: fraction,
                samples: cine.motion_blur_samples,
            });
        } else {
            commands.entity(entity).remove::<MotionBlur>();
        }

        // Lens faults. They are strongest wide open.
        let open = wide_open_factor(cine.aperture);
        vignette.intensity = (cine.lens.vignette * 0.9 * open).min(1.0);
        vignette.radius = 0.8;
        vignette.smoothness = 2.0;
        vignette.color = Color::BLACK;
        aberration.intensity = cine.lens.chromatic_aberration * 0.006 * (0.35 + 0.65 * open);

        // Film grain follows the ISO and moves every frame.
        grain.intensity = cine.lens.grain * grain_stops_for_iso(cine.iso);
        grain.size = cine.lens.grain_size;
        grain.seed = (*frame % 100_000) as f32 + 1.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// f/16 at 1/125 s and ISO 100, the sunny-16 numbers.
    fn sunny_camera() -> OcakCineCamera {
        OcakCineCamera {
            aperture: 16.0,
            shutter_speed_s: 1.0 / 125.0,
            iso: 100.0,
            ..Default::default()
        }
    }

    #[test]
    fn ev100_matches_the_photographic_formula() {
        // EV100 = log2(N^2 / t * 100 / S) = log2(256 / (1/125) * 1) = log2(32000) = 14.966.
        assert!((sunny_camera().ev100() - 14.966).abs() < 0.02, "{}", sunny_camera().ev100());
        // The default camera: f/2.8 at 1/48 s and ISO 100: log2(7.84 * 48) = log2(376.32) = 8.556.
        let ev = OcakCineCamera::default().ev100();
        assert!((ev - 8.556).abs() < 0.02, "{}", ev);
    }

    #[test]
    fn exposure_ev100_subtracts_the_compensation() {
        // Without compensation: 14.97, one stop brighter with +1.0: 15.97.
        let mut c = sunny_camera();
        assert!((c.exposure_ev100() - 14.966).abs() < 0.02, "{}", c.exposure_ev100());
        c.ev_compensation = 1.0;
        assert!((c.exposure_ev100() - 13.966).abs() < 0.02, "{}", c.exposure_ev100());
    }

    #[test]
    fn effective_sensor_width_scales_with_the_squeeze() {
        // A 2x anamorphic lens on a 36 mm sensor sees 72 mm.
        let mut c = OcakCineCamera::default();
        c.lens.anamorphic_squeeze = 2.0;
        assert!((c.effective_sensor_width_mm() - 72.0).abs() < 1e-4);
        // The squeeze is clamped to 0.1, so it never turns the sensor around.
        c.lens.anamorphic_squeeze = 0.0;
        assert!((c.effective_sensor_width_mm() - 3.6).abs() < 1e-4);
    }

    #[test]
    fn horizontal_fov_shrinks_with_a_longer_lens() {
        // 36 mm sensor: 2 * atan(18 / 35) = 0.9500 rad, 2 * atan(18 / 70) = 0.5034 rad.
        let c = OcakCineCamera::default();
        assert!((c.horizontal_fov() - 0.9500).abs() < 0.005, "{}", c.horizontal_fov());
        let c70 = OcakCineCamera { focal_length_mm: 70.0, ..Default::default() };
        let wide = c.horizontal_fov();
        let tele = c70.horizontal_fov();
        assert!((tele - 0.5034).abs() < 0.005, "{}", tele);
        assert!(tele < wide);
    }

    #[test]
    fn vertical_fov_widens_on_tall_screens() {
        // 16:9: sensor height 36 * 9/16 = 20.25 mm, 2 * atan(10.125 / 35) = 0.5632 rad.
        let c = OcakCineCamera::default();
        let wide = c.vertical_fov(16.0 / 9.0);
        assert!((wide - 0.5632).abs() < 0.005, "{}", wide);
        // 9:16 portrait: sensor height 36 / 0.5625 = 64 mm, 2 * atan(32 / 35) = 1.4814 rad.
        let tall = c.vertical_fov(9.0 / 16.0);
        assert!((tall - 1.4814).abs() < 0.005, "{}", tall);
        assert!(tall > wide);
    }

    #[test]
    fn depth_of_field_near_sits_before_far() {
        // f = 35 mm, f/2.8, CoC 0.024 mm: hyperfocal (35^2 / (2.8 * 0.024) + 35) = 18.264 m.
        // Focused at 5 m: near = 5 * 18.229 / (18.264 + 5 - 0.07) = 3.930 m,
        // far = 5 * 18.229 / (18.264 - 5) = 6.869 m.
        let c = OcakCineCamera::default();
        let (near, far) = c.depth_of_field_limits_m();
        assert!((near - 3.930).abs() < 0.02, "{}", near);
        assert!((far - 6.869).abs() < 0.02, "{}", far);
        assert!(near < 5.0 && 5.0 < far);
    }

    #[test]
    fn depth_of_field_far_is_endless_at_the_hyperfocal_distance() {
        // Focused past the 18.264 m hyperfocal distance, the far limit is infinity.
        let c = OcakCineCamera { focus_distance_m: 18.5, ..Default::default() };
        let (near, far) = c.depth_of_field_limits_m();
        assert!(far.is_infinite(), "{}", far);
        assert!(near > 0.0 && near < 18.5);
    }

    #[test]
    fn make_mask_is_the_right_size_and_brightest_at_the_centre() {
        let image = make_mask(|d| (1.0 - d).max(0.0));
        assert_eq!(image.width(), METERING_MASK_SIZE.0);
        assert_eq!(image.height(), METERING_MASK_SIZE.1);
        let data = image.data.as_ref().expect("mask data");
        assert_eq!(data.len(), (METERING_MASK_SIZE.0 * METERING_MASK_SIZE.1) as usize);
        // The pixel nearest the centre sits at d = sqrt(2) * 0.0278 / (64/36) = 0.0221,
        // so its weight is 0.9779 and its byte is round(0.9779 * 255) = 249.
        let centre = data[17 * METERING_MASK_SIZE.0 as usize + 31];
        assert!((centre as i32 - 249).abs() <= 1, "{}", centre);
        // A frame corner is at d = 1.13, outside the 1.0 falloff, so its byte is 0.
        assert_eq!(data[0], 0);
    }
}
