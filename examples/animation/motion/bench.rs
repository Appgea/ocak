use super::actor::{Actor, Library, DT};
use std::time::Instant;

pub(super) fn cpu_bench(lib: &Library) {
    let mut actors: Vec<_> = (0..100).map(|i| Actor::new(lib, i * 9)).collect();
    let start = Instant::now();
    for tick in 0..180 {
        for (i, actor) in actors.iter_mut().enumerate() {
            actor.step(lib, (tick + i) as f32 * DT);
        }
        std::hint::black_box(&actors);
    }
    let per = start.elapsed().as_secs_f64() * 1000.0 / 18000.0;
    let start = Instant::now();
    for _ in 0..30 {
        for a in &actors {
            std::hint::black_box(lib.db.nearest(std::hint::black_box(&a.last_query)));
        }
    }
    println!("{} motion frames; search {:.3} us/query; 100 characters {:.4} ms/character ({:.3} ms/tick)",lib.frames.len(),start.elapsed().as_secs_f64()*1e6/3000.0,per,100.0*per);
}

/// Evaluate speed changes independently of the renderer on level ground.
pub(super) fn speed_change_skate(lib: &Library) {
    use super::actor::predict;
    use glam::{Quat, Vec3};
    let mut actor = Actor::new(lib, 0);
    let mut root = Vec3::ZERO;
    let mut speed = 0.0_f32;
    let mut anchors = [None; 2];
    let mut peak = 0.0_f32;
    let mut samples = 0;
    for tick in 0..420 {
        let desired = match tick {
            60..150 => 3.6,
            150..240 => 6.4,
            _ => 0.0,
        };
        let last = speed;
        speed += (desired - speed).clamp(-12.0 * DT, 9.0 * DT);
        let velocity = Vec3::Z * speed;
        root += velocity * DT;
        let future = predict(root, 0.0, velocity, Vec3::Z * desired);
        actor.drive(
            lib,
            root,
            0.0,
            velocity,
            future,
            None,
            DT,
            Vec3::Z,
            |origin, _, max| {
                (0.0..=max)
                    .contains(&origin.y)
                    .then_some((origin.y, Vec3::Y))
            },
        );
        for (i, bone) in [4, 8].into_iter().enumerate() {
            if actor.weights[i] < 0.95 {
                anchors[i] = None;
                continue;
            }
            let toe = root + Quat::from_rotation_y(actor.yaw) * actor.pose[bone].p;
            let anchor = *anchors[i].get_or_insert(toe);
            if (speed - last).abs() > 0.01 {
                peak = peak.max((toe - anchor).with_y(0.0).length() * 100.0);
                samples += 1;
            }
        }
    }
    println!(
        "flat acceleration and braking: {peak:.3} cm peak planted toe drift ({samples} samples)"
    );
    assert!(samples > 0 && peak.is_finite());
}

/// Walk the multi-clip character uphill. Measure each toe from its first firm contact.
pub(super) fn uneven_ground_skate(lib: &Library) {
    use super::actor::{ground, predict};
    use glam::Vec3;
    let mut actor = Actor::new(lib, 0);
    let mut anchors = [None; 2];
    let mut samples = [0; 3];
    let mut peak_cm = [0.0_f32; 3];
    let velocity = Vec3::Z * 1.6;
    for tick in 0..330 {
        let z = tick as f32 * DT * velocity.z - 1.0;
        let root = Vec3::new(0.0, ground(z).0, z);
        let future = predict(root, 0.0, velocity, velocity);
        actor.drive(
            lib,
            root,
            0.0,
            velocity,
            future,
            None,
            DT,
            Vec3::Z,
            |origin, _, max| {
                let (y, normal) = ground(origin.z);
                let d = origin.y - y;
                (0.0..=max).contains(&d).then_some((d, normal))
            },
        );
        for (i, bone) in [4, 8].into_iter().enumerate() {
            if actor.weights[i] < 0.95 {
                anchors[i] = None;
                continue;
            }
            let toe = root + actor.pose[bone].p;
            let anchor = *anchors[i].get_or_insert(toe);
            let zone = if anchor.z < 1.5 {
                0
            } else if anchor.z < 3.5 {
                1
            } else if (4.1..6.62).contains(&anchor.z) {
                2
            } else {
                continue;
            };
            samples[zone] += 1;
            peak_cm[zone] = peak_cm[zone].max((toe - anchor).with_y(0.0).length() * 100.0);
        }
    }
    assert!(samples.iter().all(|n| *n > 0));
    assert!(
        peak_cm.iter().all(|cm| *cm < 0.1),
        "toe drift in cm: {peak_cm:?}"
    );
    println!("analytic flat, slope, stairs: peak planted toe drift {peak_cm:.3?} cm over {samples:?} samples");
}
