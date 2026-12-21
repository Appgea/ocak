//! Pure photography math for [`OcakCineCamera`](super::OcakCineCamera).
//!
//! Lengths in these functions are in millimeters unless the name says meters.

use bevy_math::ops;

/// The lens setting that is brightest to the sensor in the formulas below, f/1.4.
pub const WIDE_OPEN_F_STOP: f32 = 1.4;

/// `log2(0.18)`, the middle gray an auto exposure meter aims the average luminance at.
pub const MIDDLE_GRAY_EV: f32 = -2.473_931;

/// Exposure value at ISO 100: `EV100 = log2(N² / t · 100 / S)`.
///
/// * `f_stop` is the aperture number N.
/// * `shutter_s` is the exposure time t in seconds.
/// * `iso` is the sensor sensitivity S.
///
/// A higher EV100 means a darker image for the same light. Bright sun at f/16, 1/100 s, ISO 100 is
/// about 15.
pub fn ev100(f_stop: f32, shutter_s: f32, iso: f32) -> f32 {
    ops::log2(f_stop * f_stop / shutter_s * (100.0 / iso))
}

/// The shutter time that gives `target_ev100` at the given aperture and ISO.
pub fn shutter_for_ev100(target_ev100: f32, f_stop: f32, iso: f32) -> f32 {
    f_stop * f_stop * (100.0 / iso) / ops::exp2(target_ev100)
}

/// The vertical field of view, in radians, of a sensor of height `sensor_mm` behind a lens of
/// `focal_length_mm`.
pub fn fov_from_focal_length(sensor_mm: f32, focal_length_mm: f32) -> f32 {
    2.0 * ops::atan(sensor_mm / (2.0 * focal_length_mm))
}

/// The focal length, in millimeters, that gives `fov` on a sensor of `sensor_mm`.
pub fn focal_length_from_fov(sensor_mm: f32, fov: f32) -> f32 {
    0.5 * sensor_mm / ops::tan(0.5 * fov)
}

/// The fraction of a frame the shutter is open, as the motion blur pass wants it.
///
/// `1.0` is a 360 degree shutter: the blur is as long as the motion in one frame. A 180 degree
/// shutter is `0.5`.
pub fn shutter_fraction(shutter_s: f32, frame_dt_s: f32) -> f32 {
    if frame_dt_s <= 0.0 {
        return 0.0;
    }
    shutter_s / frame_dt_s
}

/// The diameter, in millimeters on the sensor, of the circle a point at `distance_m` draws when the
/// lens is focused at `focus_m`.
///
/// This is the thin lens formula, the same one the depth of field pass uses.
pub fn circle_of_confusion_mm(
    focal_length_mm: f32,
    f_stop: f32,
    focus_m: f32,
    distance_m: f32,
) -> f32 {
    let f = focal_length_mm * 0.001;
    let s = focus_m;
    let coc_m = f * f / (f_stop * (s - f).max(1e-6)) * (distance_m - s).abs() / distance_m;
    coc_m * 1000.0
}

/// The hyperfocal distance in meters: focus here and everything from half of it to infinity is
/// acceptably sharp. `coc_mm` is the circle of confusion you accept, 0.03 mm for full frame.
pub fn hyperfocal_distance_m(focal_length_mm: f32, f_stop: f32, coc_mm: f32) -> f32 {
    let f = focal_length_mm;
    (f * f / (f_stop * coc_mm) + f) * 0.001
}

/// The near and far limits, in meters, of what is acceptably sharp.
///
/// The far limit is `f32::INFINITY` when the focus is at or past the hyperfocal distance.
pub fn depth_of_field_limits_m(
    focal_length_mm: f32,
    f_stop: f32,
    focus_m: f32,
    coc_mm: f32,
) -> (f32, f32) {
    let h = hyperfocal_distance_m(focal_length_mm, f_stop, coc_mm);
    let f = focal_length_mm * 0.001;
    let near = focus_m * (h - f) / (h + focus_m - 2.0 * f);
    let far = if focus_m >= h {
        f32::INFINITY
    } else {
        focus_m * (h - f) / (h - focus_m)
    };
    (near, far)
}

/// How much the lens still shows its wide open flaws at this aperture: `1.0` at f/1.4 and
/// halving with every two stops of closing down.
///
/// Vignetting, chromatic aberration and other lens faults get weaker as the lens is stopped
/// down, because the rays then use only the clean middle of the glass.
pub fn wide_open_factor(f_stop: f32) -> f32 {
    let stops_closed = (2.0 * ops::log2(f_stop / WIDE_OPEN_F_STOP)).max(0.0);
    ops::exp2(-stops_closed / 2.0)
}

/// Grain strength in stops of noise (one standard deviation) for an ISO.
///
/// It grows with the square root of the gain, as shot noise does.
pub fn grain_stops_for_iso(iso: f32) -> f32 {
    (0.04 * ops::sqrt((iso / 100.0).max(0.0))).min(0.35)
}

/// Moves a focus distance toward its target with the same speed in every part of the range.
///
/// Distances are smoothed in log space: a pull from 1 m to 100 m takes as long as a pull from
/// 0.5 m to 50 m. `speed` is in 1/s, a larger value snaps faster. `speed <= 0` snaps right away.
pub fn smooth_focus(current_m: f32, target_m: f32, speed: f32, dt_s: f32) -> f32 {
    if speed <= 0.0 || !current_m.is_finite() || current_m <= 0.0 {
        return target_m;
    }
    let t = 1.0 - ops::exp(-speed * dt_s);
    current_m * ops::powf(target_m / current_m, t)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn ev100_matches_the_textbook_values() {
        // The sunny 16 rule: f/16, 1/100 s, ISO 100 is about EV 14.6.
        assert!(close(ev100(16.0, 0.01, 100.0), 14.64, 0.01));
        // f/1, 1 s, ISO 100 is EV 0 by definition.
        assert!(close(ev100(1.0, 1.0, 100.0), 0.0, 1e-5));
        // f/2.8, 1/60 s, ISO 100 is about EV 8.9.
        assert!(close(ev100(2.8, 1.0 / 60.0, 100.0), 8.88, 0.01));
    }

    #[test]
    fn middle_gray_constant_is_log2_of_point_18() {
        assert!(close(MIDDLE_GRAY_EV, 0.18f32.log2(), 1e-5));
    }

    #[test]
    fn one_stop_changes_ev_by_one() {
        let base = ev100(4.0, 1.0 / 125.0, 100.0);
        // Double the time: one stop more light.
        assert!(close(ev100(4.0, 1.0 / 62.5, 100.0), base - 1.0, 1e-4));
        // Double the ISO: one stop more light.
        assert!(close(ev100(4.0, 1.0 / 125.0, 200.0), base - 1.0, 1e-4));
        // f-number times sqrt(2): one stop less light.
        assert!(close(
            ev100(4.0 * core::f32::consts::SQRT_2, 1.0 / 125.0, 100.0),
            base + 1.0,
            1e-4
        ));
    }

    #[test]
    fn shutter_for_ev_is_the_inverse() {
        let ev = ev100(5.6, 1.0 / 250.0, 400.0);
        let t = shutter_for_ev100(ev, 5.6, 400.0);
        assert!(close(t, 1.0 / 250.0, 1e-6));
    }

    #[test]
    fn fov_and_focal_length_round_trip() {
        // 50 mm on a 24 mm tall full frame sensor is a 27 degree vertical field of view.
        let fov = fov_from_focal_length(24.0, 50.0);
        assert!(close(fov.to_degrees(), 26.99, 0.02));
        assert!(close(focal_length_from_fov(24.0, fov), 50.0, 1e-3));
        // 14.5 mm on a 36 mm wide sensor is 102 degrees wide.
        assert!(close(
            fov_from_focal_length(36.0, 14.5).to_degrees(),
            102.3,
            0.3
        ));
    }

    #[test]
    fn longer_lens_means_narrower_view() {
        assert!(fov_from_focal_length(24.0, 85.0) < fov_from_focal_length(24.0, 35.0));
    }

    #[test]
    fn shutter_fraction_is_the_shutter_angle_over_360() {
        // A 180 degree shutter at 24 fps is 1/48 s, which is half a frame.
        assert!(close(shutter_fraction(1.0 / 48.0, 1.0 / 24.0), 0.5, 1e-5));
        assert_eq!(shutter_fraction(1.0 / 48.0, 0.0), 0.0);
    }

    #[test]
    fn coc_is_zero_at_focus_and_grows_with_distance_and_aperture() {
        assert!(circle_of_confusion_mm(85.0, 1.4, 3.0, 3.0) < 1e-6);
        let near = circle_of_confusion_mm(85.0, 1.4, 3.0, 5.0);
        let far = circle_of_confusion_mm(85.0, 1.4, 3.0, 50.0);
        assert!(far > near);
        // Doubling the f-number, two stops, halves the blur.
        let stopped = circle_of_confusion_mm(85.0, 2.8, 3.0, 50.0);
        assert!(close(stopped, far / 2.0, far * 0.001));
        // A reference value: 85 mm f/1.4, focus 3 m, a point at infinity blurs to 1.77 mm.
        let inf = circle_of_confusion_mm(85.0, 1.4, 3.0, 1.0e9);
        assert!(close(inf, 1.77, 0.02));
    }

    #[test]
    fn hyperfocal_matches_the_known_value() {
        // 50 mm at f/8 with a 0.03 mm circle: about 10.5 m.
        let h = hyperfocal_distance_m(50.0, 8.0, 0.03);
        assert!(close(h, 10.46, 0.02));
        let (near, far) = depth_of_field_limits_m(50.0, 8.0, h, 0.03);
        assert!(close(near, h / 2.0, 0.05));
        assert!(far.is_infinite());
    }

    #[test]
    fn depth_of_field_limits_surround_the_focus() {
        let (near, far) = depth_of_field_limits_m(85.0, 1.4, 3.0, 0.03);
        assert!(near < 3.0 && far > 3.0);
        // Stopping down widens the sharp zone.
        let (near8, far8) = depth_of_field_limits_m(85.0, 8.0, 3.0, 0.03);
        assert!(near8 < near && far8 > far);
    }

    #[test]
    fn lens_faults_fade_as_the_lens_closes() {
        assert!(close(wide_open_factor(1.4), 1.0, 1e-5));
        assert!(close(wide_open_factor(2.8), 0.5, 1e-4));
        assert!(close(wide_open_factor(5.6), 0.25, 1e-4));
        // Faster than f/1.4 never goes above one.
        assert!(close(wide_open_factor(1.0), 1.0, 1e-5));
    }

    #[test]
    fn grain_grows_with_iso_and_is_capped() {
        assert!(grain_stops_for_iso(100.0) < grain_stops_for_iso(800.0));
        assert!(close(grain_stops_for_iso(100.0), 0.04, 1e-5));
        assert!(close(grain_stops_for_iso(1.0e7), 0.35, 1e-5));
    }

    #[test]
    fn focus_smoothing_moves_toward_the_target_and_never_past_it() {
        let mut d = 2.0;
        for _ in 0..600 {
            d = smooth_focus(d, 20.0, 4.0, 1.0 / 60.0);
            assert!(d <= 20.0001);
        }
        assert!(close(d, 20.0, 0.01));
        // Speed zero snaps.
        assert_eq!(smooth_focus(2.0, 20.0, 0.0, 0.016), 20.0);
        // A pull is symmetric in log space: halfway in time is the geometric mean.
        let half = smooth_focus(1.0, 100.0, 1.0, core::f32::consts::LN_2);
        assert!(close(half, 10.0, 0.01));
    }
}
