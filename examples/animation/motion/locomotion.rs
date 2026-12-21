pub const PLAYER_BONES: [&str; BONES] = [
    "pelvis",
    "thigh_r",
    "calf_r",
    "foot_r",
    "ball_r",
    "thigh_l",
    "calf_l",
    "foot_l",
    "ball_l",
    "spine_01",
    "spine_03",
    "upperarm_r",
    "lowerarm_r",
    "hand_r",
    "upperarm_l",
    "lowerarm_l",
    "hand_l",
    "neck_01",
    "Head",
];

impl Library {
    pub fn locomotion(bytes: &[u8]) -> Self {
        let mut words = bytes
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()));
        let mut frames = Vec::new();
        let mut features = Vec::new();
        let mut next = Vec::new();
        let mut clip_starts = Vec::new();
        let mut flat_feet = [Quat::IDENTITY; 2];
        while let Some(count) = words.next() {
            let count = count as usize;
            let start = frames.len();
            clip_starts.push(start);
            let mut read = || f32::from_bits(words.next().expect("truncated motion bake"));
            let mut poses = Vec::with_capacity(count);
            let mut roots = Vec::with_capacity(count);
            let mut yaws = Vec::with_capacity(count);
            for _ in 0..count {
                roots.push(Vec3::new(read(), read(), read()));
                yaws.push(read());
                poses.push(std::array::from_fn(|_| Joint {
                    p: Vec3::new(read(), read(), read()),
                    r: Quat::from_xyzw(read(), read(), read(), read()).normalize(),
                }));
            }
            if start == 0 {
                flat_feet = [poses[0][3].r, poses[0][7].r];
            }
            let cycle = count - 1;
            let clip = clip_starts.len() - 1;
            let looped = !matches!(clip, 4..=7 | 11 | 13);
            let root = |i: usize| {
                let t = if looped { i % cycle } else { i.min(cycle) };
                let laps = if looped { i / cycle } else { 0 };
                RootPose {
                    position: roots[t] + (roots[cycle] - roots[0]) * laps as f32,
                    yaw: yaws[t],
                }
            };
            let pose_index = |i: usize| if looped { i % cycle } else { i.min(cycle) };
            let sample = |i: usize| ClipSample {
                root: root(i),
                feet: [poses[pose_index(i)][3].p, poses[pose_index(i)][7].p],
                hip: poses[pose_index(i)][0].p,
            };
            for i in 0..cycle {
                frames.push(local(&poses[i]));
                next.push(if i + 1 < cycle {
                    start + i + 1
                } else {
                    match clip {
                        4 => clip_starts[3],
                        5..=7 | 13 => 0,
                        11 => start + cycle,
                        _ => start,
                    }
                });
                features.push(sample(i).feature(
                    sample(i + 1),
                    HORIZONS.map(|h| root(i + (h / DT).round() as usize)),
                    DT,
                ));
            }
        }
        assert_eq!(clip_starts.len(), 14);
        let db = Database::new(&features[..clip_starts[11]]);
        let sole = global(&frames[0])[3].p.y;
        Self {
            frames,
            features,
            next,
            db,
            flat_feet,
            clip_starts,
            sole,
        }
    }
}

/// Closed-form displacement of a critically damped velocity spring, with zero initial acceleration.
pub fn predict(root: Vec3, yaw: f32, velocity: Vec3, wish: Vec3) -> [(Vec3, f32); 3] {
    let target = if wish.length_squared() > 0.001 {
        wish.x.atan2(wish.z)
    } else {
        yaw
    };
    let delta = target - yaw;
    let angle = delta.sin().atan2(delta.cos());
    HORIZONS.map(|t| {
        let rate = 14.0;
        let decay = (-rate * t).exp();
        let integral = (2.0 - (2.0 + rate * t) * decay) / rate;
        (
            root + wish * t + (velocity - wish) * integral,
            yaw + angle * (1.0 - (1.0 + rate * t) * decay),
        )
    })
}
