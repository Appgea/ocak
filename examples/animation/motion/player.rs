#[allow(dead_code)]
#[path = "actor.rs"]
mod actor;

use actor::{predict, Actor, Library, DT, PARENT, PLAYER_BONES};
use bevy::prelude::*;
use ocak_game::{controller::PivotTurn, prelude::*};

#[derive(Resource)]
pub(super) struct Motion {
    toe_start: [Option<Vec3>; 2],
    pub samples: usize,
    pub peak_cm: f32,
    pub changing_speed_cm: f32,
    pub changing_speed_samples: usize,
    last_speed: f32,
    pub clips: [usize; 14],
    pub stair_samples: usize,
    pub stair_peak_cm: f32,
    pub trace: u64,
    pub pivot_angle: f32,
    pub pivot_cm: f32,
    pivot_start: Option<(f32, Vec3)>,
    lib: Library,
    actor: Actor,
    bones: Vec<Entity>,
    remainder: f32,
    airborne: bool,
    landing: usize,
}

pub fn install(app: &mut App) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../assets/ocak_motion/locomotion.bin");
    let lib =
        Library::locomotion(&std::fs::read(path).expect("Run python ocak/bake_locomotion.py"));
    let actor = Actor::new(&lib, 0);
    app.insert_resource(Motion {
        toe_start: [None; 2],
        samples: 0,
        last_speed: 0.0,
        changing_speed_cm: 0.0,
        changing_speed_samples: 0,
        peak_cm: 0.0,
        clips: [0; 14],
        stair_samples: 0,
        stair_peak_cm: 0.0,
        trace: 0,
        pivot_angle: 0.0,
        pivot_cm: 0.0,
        pivot_start: None,
        lib,
        actor,
        bones: Vec::new(),
        remainder: 0.0,
        airborne: false,
        landing: 0,
    })
    .add_plugins(bevy::realism::RealismPlugin::Raster)
    .add_systems(Startup, spawn)
    .add_systems(
        Update,
        animate
            .after(OcakGameSet::Gameplay)
            .run_if(in_state(GameState::Playing)),
    );
}

fn spawn(mut commands: Commands, assets: Res<AssetServer>, mut gate: ResMut<BootGate>) {
    let model = assets.load(GltfAssetLabel::Scene(0).from_asset("ocak_motion/locomotion.glb"));
    gate.watch(model.clone());
    commands
        .spawn(PlayerBundle {
            transform: Transform::from_translation(super::SPAWN),
            state: CharacterState::at(super::SPAWN),
            ..default()
        })
        .insert((PivotTurn::default(), Visibility::default()))
        .with_child((
            WorldAssetRoot(model),
            Transform::from_rotation(Quat::from_rotation_y(std::f32::consts::PI)),
        ));
}

fn animate(
    mut motion: ResMut<Motion>,
    names: Query<(Entity, &Name)>,
    player: Query<
        (
            &CharacterState,
            &CharacterInput,
            &ControllerConfig,
            &Facing,
            &PivotTurn,
        ),
        With<PlayerControlled>,
    >,
    camera: Query<&OrbitCamera>,
    world: Res<CollisionWorld>,
    time: Res<Time>,
    mut joints: Query<&mut Transform>,
) {
    let m = &mut *motion;
    if m.bones.is_empty() {
        let bones: Option<Vec<_>> = PLAYER_BONES
            .iter()
            .map(|bone| {
                names
                    .iter()
                    .find(|(_, n)| n.as_str() == *bone)
                    .map(|(e, _)| e)
            })
            .collect();
        let Some(bones) = bones else { return };
        m.bones = bones;
    }
    let Ok((state, input, cfg, facing, pivot)) = player.single() else {
        return;
    };
    let yaw = facing.yaw + std::f32::consts::PI;
    let wish = input.wish
        * if input.sprint {
            cfg.sprint_speed
        } else {
            cfg.walk_speed
        };
    let velocity = state.velocity.with_y(0.0);
    let gaze = camera
        .single()
        .map(|cam| Quat::from_rotation_y(cam.yaw - facing.yaw) * Vec3::Z)
        .unwrap_or(Vec3::Z);
    m.remainder += time.delta_secs().min(0.1);
    while m.remainder + 1e-7 >= DT {
        m.remainder -= DT;
        let root = state.feet - velocity * m.remainder;
        let future = predict(root, yaw, velocity, wish);
        let starts = &m.lib.clip_starts;
        let frame = m.actor.frame;
        let forced = if !state.grounded {
            m.landing = 0;
            Some(if !m.airborne {
                starts[11]
            } else if frame + 1 < starts[12] && state.velocity.y > 0.0 {
                frame + 1
            } else if (starts[12]..starts[13] - 1).contains(&frame) {
                frame + 1
            } else {
                starts[12]
            })
        } else if m.airborne || m.landing > 0 {
            m.landing += 1;
            let f = starts[13] + m.landing - 1;
            if m.landing >= 10 {
                m.landing = 0;
            }
            Some(f)
        } else if pivot.remaining.abs() > 0.001 {
            let start = starts[if pivot.remaining > 0.0 { 6 } else { 7 }];
            Some(if (start..start + 60).contains(&frame) {
                frame + 1
            } else {
                start
            })
        } else if wish.length_squared() < 0.001 {
            if (starts[5]..starts[6] - 1).contains(&frame) {
                Some(frame + 1)
            } else if velocity.length() > 0.4 {
                Some(starts[5])
            } else if frame < starts[1] {
                Some((frame + 1) % starts[1])
            } else {
                Some(0)
            }
        } else {
            None
        };
        if state.grounded && pivot.remaining.abs() > 0.001 && velocity.length() < 0.1 {
            let (start_yaw, start_root) = *m.pivot_start.get_or_insert((yaw, root));
            let delta = yaw - start_yaw;
            let angle = delta.sin().atan2(delta.cos()).abs();
            if angle > m.pivot_angle {
                m.pivot_angle = angle;
                m.pivot_cm = (root - start_root).xz().length() * 100.0;
            }
        } else {
            m.pivot_start = None;
        }
        m.airborne = !state.grounded;
        m.actor.drive(
            &m.lib,
            root,
            yaw,
            velocity,
            future,
            forced,
            DT,
            gaze,
            |origin, _, max| {
                state
                    .grounded
                    .then(|| world.floor_below(origin, max))
                    .flatten()
                    .map(|(height, normal)| (origin.y - height, normal))
            },
        );
        let clip = starts.partition_point(|&start| start <= m.actor.frame) - 1;
        m.clips[clip] += 1;
        for value in [
            root.x.to_bits(),
            root.y.to_bits(),
            root.z.to_bits(),
            yaw.to_bits(),
            m.actor.frame as u32,
        ] {
            m.trace = m.trace.wrapping_mul(16777619) ^ u64::from(value);
        }
        for (i, bone) in [4, 8].into_iter().enumerate() {
            if state.grounded && m.actor.weights[i] >= 0.95 {
                let toe = root + Quat::from_rotation_y(yaw) * m.actor.pose[bone].p;
                let anchor = *m.toe_start[i].get_or_insert(toe);
                let drift = (toe - anchor).xz().length() * 100.0;
                m.peak_cm = m.peak_cm.max(drift);
                if (velocity.length() - m.last_speed).abs() > 0.01 {
                    m.changing_speed_samples += 1;
                    m.changing_speed_cm = m.changing_speed_cm.max(drift);
                }
                if (toe.x + 6.0).abs() <= 1.5 && (-1.6..2.0).contains(&toe.z) {
                    m.stair_samples += 1;
                    m.stair_peak_cm = m.stair_peak_cm.max(drift);
                }
                m.samples += 1;
            } else {
                m.toe_start[i] = None;
            }
        }
        m.last_speed = velocity.length();
    }
    for (i, &entity) in m.bones.iter().enumerate() {
        let joint = m.actor.pose[i];
        let mut t = joints.get_mut(entity).unwrap();
        if i == 0 {
            t.translation = joint.p;
            t.rotation = joint.r;
        } else {
            let parent = m.actor.pose[PARENT[i]];
            t.translation = parent.r.inverse() * (joint.p - parent.p);
            t.rotation = parent.r.inverse() * joint.r;
        }
    }
}
