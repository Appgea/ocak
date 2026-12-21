//! Jointed ragdolls for skinned characters, with a blend from animation.
//!
//! A [`RagdollRig`] on the character's scene root names the skeleton joints that form each bone.
//! While the character is [`RigState::Animated`] the rig only watches joint motion. A
//! [`KnockDown`] (added by hand, or by a hard hit on the hurtbox) makes one capsule body per
//! bone at the current pose, with the animation's own speed. Bones are joined by ball joints
//! with swing and twist limits, and by hinges with angle limits at knees and elbows. For
//! [`RagdollRig::blend_time`] seconds the drawn skeleton blends from the animation to the
//! physics pose. Then the animation stops.
//!
//! Limits are measured from the skeleton's rest pose, read from the joints' own local
//! transforms before any animation plays.

use super::*;
use crate::{animation::AnimationPlayer, prelude::*};
use alloc::{string::String, vec::Vec};
use bevy_platform::collections::HashMap;

/// What kind of joint ties a bone to its parent bone.
#[derive(Clone, Copy, Debug)]
pub enum JointSpec {
    /// The first bone. It has no joint.
    Root,
    /// A ball joint. Angles in radians.
    Ball {
        /// Half angle of the swing cone around the bone axis.
        swing: f32,
        /// Twist limit about the bone axis, in both directions.
        twist: f32,
    },
    /// A hinge that bends the bone toward the character's front (`forward = true`, an elbow)
    /// or back (`forward = false`, a knee).
    Hinge {
        /// Bends toward the front.
        forward: bool,
        /// Largest bend in radians.
        max: f32,
    },
}

/// One capsule bone.
#[derive(Clone, Debug)]
pub struct BoneSpec {
    /// Skeleton joint at the start of the bone. The capsule body sits on this joint.
    pub from: &'static str,
    /// Skeleton joint at the far end.
    pub to: &'static str,
    /// Metres the capsule reaches past `to` (hands, feet and head).
    pub extend: f32,
    /// Capsule radius in metres.
    pub radius: f32,
    /// Mass in kilograms.
    pub mass: f32,
    /// Index of the parent bone.
    pub parent: Option<usize>,
    /// How this bone joins the parent.
    pub joint: JointSpec,
}

/// A character's bones and the joints that tell front from up.
#[derive(Clone, Debug)]
pub struct RagdollSpec {
    /// Bones. A parent must come before its children.
    pub bones: Vec<BoneSpec>,
    /// Joints whose rest positions point to the front of the character: from heel to toe.
    pub forward: (&'static str, &'static str),
    /// Joints whose rest positions point up: from pelvis to neck.
    pub up: (&'static str, &'static str),
}

impl RagdollSpec {
    /// Bones for the Khronos "Cesium Man" sample (Cesium, CC BY 4.0). The character is about
    /// 1.5 m tall.
    pub fn cesium_man() -> Self {
        let bone = |from, to, extend, radius, mass, parent, joint| BoneSpec {
            from,
            to,
            extend,
            radius,
            mass,
            parent,
            joint,
        };
        let ball = |swing, twist| JointSpec::Ball { swing, twist };
        let knee = JointSpec::Hinge {
            forward: false,
            max: 2.4,
        };
        let elbow = JointSpec::Hinge {
            forward: true,
            max: 2.3,
        };
        Self {
            bones: alloc::vec![
                bone("Skeleton_torso_joint_1", "Skeleton_torso_joint_2", 0.0, 0.11, 12.0, None, JointSpec::Root),
                bone("Skeleton_torso_joint_2", "Skeleton_neck_joint_1", 0.0, 0.12, 22.0, Some(0), ball(0.5, 0.4)),
                bone("Skeleton_neck_joint_1", "Skeleton_neck_joint_2", 0.11, 0.085, 5.0, Some(1), ball(0.7, 0.8)),
                bone("Skeleton_arm_joint_L__4_", "Skeleton_arm_joint_L__3_", 0.0, 0.045, 2.0, Some(1), ball(1.5, 0.7)),
                bone("Skeleton_arm_joint_L__3_", "Skeleton_arm_joint_L__2_", 0.07, 0.04, 1.5, Some(3), elbow),
                bone("Skeleton_arm_joint_R", "Skeleton_arm_joint_R__2_", 0.0, 0.045, 2.0, Some(1), ball(1.5, 0.7)),
                bone("Skeleton_arm_joint_R__2_", "Skeleton_arm_joint_R__3_", 0.07, 0.04, 1.5, Some(5), elbow),
                bone("leg_joint_L_1", "leg_joint_L_2", 0.0, 0.07, 7.0, Some(0), ball(1.1, 0.4)),
                bone("leg_joint_L_2", "leg_joint_L_3", 0.0, 0.055, 4.0, Some(7), knee),
                bone("leg_joint_L_3", "leg_joint_L_5", 0.06, 0.05, 1.2, Some(8), ball(0.5, 0.2)),
                bone("leg_joint_R_1", "leg_joint_R_2", 0.0, 0.07, 7.0, Some(0), ball(1.1, 0.4)),
                bone("leg_joint_R_2", "leg_joint_R_3", 0.0, 0.055, 4.0, Some(10), knee),
                bone("leg_joint_R_3", "leg_joint_R_5", 0.06, 0.05, 1.2, Some(11), ball(0.5, 0.2)),
            ],
            forward: ("leg_joint_R_3", "leg_joint_R_5"),
            up: ("Skeleton_torso_joint_1", "Skeleton_neck_joint_1"),
        }
    }
}

/// Where a character is between animation and ragdoll.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RigState {
    /// Playing animation. Bodies do not exist yet.
    Animated,
    /// Physics bodies exist. The drawn pose blends toward them. Seconds since the knock-down.
    Blending(f32),
    /// Fully physical.
    Ragdoll,
}

/// Put this on the scene root of a skinned character.
#[derive(Component, Debug)]
pub struct RagdollRig {
    /// Bones and joints.
    pub spec: RagdollSpec,
    /// Seconds from the knock-down until the pose is fully physical.
    pub blend_time: f32,
    /// Current state.
    pub state: RigState,
    /// Hits harder than this (N s, in one step) knock the character down. Needs a collider and a
    /// kinematic body on the same entity.
    pub knock_impulse: f32,
    joints: HashMap<&'static str, Entity>,
    rest: HashMap<&'static str, Transform>,
    rest_global: HashMap<&'static str, Transform>,
    last: HashMap<&'static str, Vec3>,
    velocity: HashMap<&'static str, Vec3>,
    bodies: Vec<Entity>,
    order: Vec<&'static str>,
}

impl RagdollRig {
    /// A rig with the given bones.
    pub fn new(spec: RagdollSpec) -> Self {
        Self {
            spec,
            blend_time: 0.35,
            state: RigState::Animated,
            knock_impulse: 40.0,
            joints: default(),
            rest: default(),
            rest_global: default(),
            last: default(),
            velocity: default(),
            bodies: Vec::new(),
            order: Vec::new(),
        }
    }

    /// The physics bodies, in the order of [`RagdollSpec::bones`]. Empty until knocked down.
    pub fn bodies(&self) -> &[Entity] {
        &self.bodies
    }

    /// True once all the skeleton joints have been found.
    pub fn is_ready(&self) -> bool {
        !self.rest.is_empty()
    }
}

/// Add to a rig to knock the character down now.
#[derive(Component, Clone, Copy, Debug)]
pub struct KnockDown {
    /// Extra velocity change in m/s given to every bone.
    pub push: Vec3,
}

/// Marks a ragdoll bone body.
#[derive(Component, Clone, Copy, Debug)]
pub struct RagdollBone {
    /// The rig's scene root.
    pub rig: Entity,
    /// Index in [`RagdollSpec::bones`].
    pub index: usize,
}

/// Installs the ragdoll systems. Needs [`OcakPhysicsPlugin`] and the animation plugin.
pub struct RagdollPlugin;

impl Plugin for RagdollPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(
            Update,
            (find_joints, watch_motion, knock_down).chain(),
        )
        .add_systems(FixedPostUpdate, detect_hits.after(PhysicsSystems::StepSimulation))
        .add_systems(
            PostUpdate,
            drive_skeleton
                .after(AnimationSystems)
                .before(TransformSystems::Propagate),
        );
    }
}

fn find_joints(
    mut rigs: Query<(Entity, &mut RagdollRig)>,
    names: Query<(Entity, &Name)>,
    children: Query<&Children>,
    locals: Query<&Transform>,
    parents: Query<&ChildOf>,
) {
    for (root, mut rig) in &mut rigs {
        if rig.is_ready() {
            continue;
        }
        let wanted: Vec<&'static str> = rig
            .spec
            .bones
            .iter()
            .flat_map(|b| [b.from, b.to])
            .chain([rig.spec.forward.0, rig.spec.forward.1, rig.spec.up.0, rig.spec.up.1])
            .collect();
        let mut found: HashMap<&'static str, Entity> = HashMap::default();
        for entity in children.iter_descendants(root) {
            if let Ok((_, name)) = names.get(entity)
                && let Some(w) = wanted.iter().find(|w| **w == name.as_str())
            {
                found.insert(*w, entity);
            }
        }
        if wanted.iter().any(|w| !found.contains_key(w)) {
            continue;
        }
        // Rest pose: each joint's local transform now, and its transform relative to the root.
        let mut rest = HashMap::default();
        let mut rest_global = HashMap::default();
        for (&name, &entity) in &found {
            let local = locals.get(entity).copied().unwrap_or_default();
            rest.insert(name, local);
            let mut chain = alloc::vec![local];
            let mut cursor = entity;
            while let Ok(parent) = parents.get(cursor) {
                if parent.parent() == root {
                    break;
                }
                cursor = parent.parent();
                chain.push(locals.get(cursor).copied().unwrap_or_default());
            }
            let mut global = Transform::IDENTITY;
            for local in chain.iter().rev() {
                global = global.mul_transform(*local);
            }
            rest_global.insert(name, global);
        }
        // Parents first, for writing the skeleton back.
        let mut order: Vec<&'static str> = Vec::new();
        let mut stack = alloc::vec![];
        for entity in children.iter_descendants(root) {
            if let Some((name, _)) = found.iter().find(|(_, e)| **e == entity) {
                stack.push(*name);
            }
        }
        order.extend(stack);
        rig.order = order;
        rig.joints = found;
        rig.rest = rest;
        rig.rest_global = rest_global;
    }
}

fn watch_motion(
    time: Res<Time>,
    globals: Query<&GlobalTransform>,
    mut rigs: Query<&mut RagdollRig>,
) {
    let dt = time.delta_secs();
    for mut rig in &mut rigs {
        if !rig.is_ready() || rig.state != RigState::Animated {
            continue;
        }
        let joints: Vec<(&'static str, Entity)> = rig.joints.iter().map(|(k, v)| (*k, *v)).collect();
        for (name, entity) in joints {
            let Ok(global) = globals.get(entity) else {
                continue;
            };
            let position = global.translation();
            if let Some(previous) = rig.last.get(name).copied()
                && dt > 0.0
            {
                let velocity = (position - previous) / dt;
                rig.velocity.insert(name, velocity);
            }
            rig.last.insert(name, position);
        }
    }
}

fn detect_hits(
    mut commands: Commands,
    graph: Res<ContactGraph>,
    rigs: Query<(Entity, &RagdollRig)>,
    velocities: Query<&LinearVelocity>,
) {
    for (entity, rig) in &rigs {
        if rig.state != RigState::Animated || !rig.is_ready() {
            continue;
        }
        for pair in graph.contact_pairs_with(entity) {
            if pair.total_normal_impulse_magnitude() < rig.knock_impulse {
                continue;
            }
            let other = if pair.body1 == Some(entity) { pair.body2 } else { pair.body1 };
            let push = other
                .and_then(|o| velocities.get(o).ok())
                .map_or(Vec3::ZERO, |v| v.0 * 0.15);
            commands.entity(entity).insert(KnockDown { push });
            break;
        }
    }
}

#[allow(clippy::type_complexity)]
fn knock_down(
    mut commands: Commands,
    mut rigs: Query<(Entity, &mut RagdollRig, &KnockDown, &GlobalTransform)>,
    globals: Query<&GlobalTransform>,
) {
    for (root, mut rig, knock, root_global) in &mut rigs {
        commands.entity(root).remove::<KnockDown>();
        if rig.state != RigState::Animated || !rig.is_ready() {
            continue;
        }
        // Remove the hurtbox: the bones take over.
        commands
            .entity(root)
            .remove::<(RigidBody, Collider, LinearVelocity)>();
        let root_rotation = root_global.rotation();
        let rest_rotation = |name: &str| rig.rest_global[name].rotation;
        let rest_position = |name: &str| rig.rest_global[name].translation;
        // Which way is up and which way is front, in the character's rest frame.
        let up = (rest_position(rig.spec.up.1) - rest_position(rig.spec.up.0)).normalize_or(Vec3::Y);
        let mut front = rest_position(rig.spec.forward.1) - rest_position(rig.spec.forward.0);
        front -= up * front.dot(up);
        let front = front.normalize_or(Vec3::Z);

        let mut bodies: Vec<Entity> = Vec::new();
        let mut world: Vec<(Vec3, Quat)> = Vec::new();
        let layers = CollisionLayers::new(0b10u32, 0b01u32);
        for (index, bone) in rig.spec.bones.iter().enumerate() {
            let joint = rig.joints[bone.from];
            let joint_global = globals.get(joint).copied().unwrap_or_default();
            let (_, rotation, translation) = joint_global.to_scale_rotation_translation();
            let end = globals
                .get(rig.joints[bone.to])
                .map_or(translation, |g| g.translation());
            let along = end - translation;
            let length = along.length() + bone.extend;
            let local_dir = rotation.inverse() * along.normalize_or(Vec3::Y);
            let capsule_length = (length - 2.0 * bone.radius).max(0.01);
            let capsule = Collider::capsule(bone.radius, capsule_length);
            let mid = local_dir * (length * 0.5);
            let collider = Collider::compound(alloc::vec![(
                mid,
                Quat::from_rotation_arc(Vec3::Y, local_dir),
                capsule
            )]);
            let velocity = rig.velocity.get(bone.from).copied().unwrap_or_default() + knock.push;
            let body = commands
                .spawn((
                    RagdollBone { rig: root, index },
                    RigidBody::Dynamic,
                    collider,
                    Mass(bone.mass),
                    Transform {
                        translation,
                        rotation,
                        scale: Vec3::ONE,
                    },
                    LinearVelocity(velocity),
                    LinearDamping(0.12),
                    AngularDamping(0.9),
                    Friction::new(0.9),
                    layers,
                ))
                .id();
            bodies.push(body);
            world.push((translation, rotation));
        }
        for (index, bone) in rig.spec.bones.iter().enumerate() {
            let Some(parent) = bone.parent else {
                continue;
            };
            let (child_pos, _) = world[index];
            let (parent_pos, parent_rot) = world[parent];
            let anchor = parent_rot.inverse() * (child_pos - parent_pos);
            let parent_bone = &rig.spec.bones[parent];
            let rest_dir = (rest_position(bone.to) - rest_position(bone.from)).normalize_or(Vec3::Y);
            let rest_parent = rest_rotation(parent_bone.from);
            let rest_child = rest_rotation(bone.from);
            let _ = root_rotation;
            let (axis_dir, axis_from) = match bone.joint {
                JointSpec::Hinge { forward, .. } => {
                    let toward = if forward { front } else { -front };
                    let axis = rest_dir.cross(toward).normalize_or(Vec3::X);
                    (axis, Vec3::Z)
                }
                _ => (rest_dir, Vec3::Y),
            };
            // Joint frame in each body: the same direction in the world at rest.
            let basis1 = Quat::from_rotation_arc(axis_from, rest_parent.inverse() * axis_dir);
            let basis2 = Quat::from_rotation_arc(axis_from, rest_child.inverse() * axis_dir);
            let frame1 = Isometry3d::new(anchor, basis1);
            let frame2 = Isometry3d::new(Vec3::ZERO, basis2);
            match bone.joint {
                JointSpec::Root => {}
                JointSpec::Ball { swing, twist } => {
                    commands.spawn((
                        SphericalJoint::new(bodies[parent], bodies[index])
                            .with_local_frame1(frame1)
                            .with_local_frame2(frame2)
                            .with_swing_limits(0.0, swing)
                            .with_twist_limits(-twist, twist),
                        JointCollisionDisabled,
                    ));
                }
                JointSpec::Hinge { max, .. } => {
                    commands.spawn((
                        RevoluteJoint::new(bodies[parent], bodies[index])
                            .with_local_frame1(frame1)
                            .with_local_frame2(frame2)
                            .with_angle_limits(0.0, max),
                        JointCollisionDisabled,
                    ));
                }
            }
        }
        rig.bodies = bodies;
        rig.state = RigState::Blending(0.0);
    }
}

#[allow(clippy::type_complexity)]
fn drive_skeleton(
    mut commands: Commands,
    time: Res<Time>,
    mut rigs: Query<(Entity, &mut RagdollRig)>,
    bodies: Query<&Transform, (With<RagdollBone>, Without<RagdollRig>)>,
    mut locals: Query<&mut Transform, (Without<RagdollBone>, Without<RagdollRig>)>,
    globals: Query<&GlobalTransform>,
    parents: Query<&ChildOf>,
    players: Query<Entity, With<AnimationPlayer>>,
    children: Query<&Children>,
) {
    let dt = time.delta_secs();
    for (root, mut rig) in &mut rigs {
        let weight = match rig.state {
            RigState::Animated => continue,
            RigState::Blending(t) => {
                let next = t + dt;
                let blend = rig.blend_time.max(1e-3);
                rig.state = if next >= blend {
                    RigState::Ragdoll
                } else {
                    RigState::Blending(next)
                };
                let x = (next / blend).clamp(0.0, 1.0);
                x * x * (3.0 - 2.0 * x)
            }
            RigState::Ragdoll => 1.0,
        };
        if rig.state == RigState::Ragdoll {
            for entity in children.iter_descendants(root) {
                if players.contains(entity) {
                    commands.entity(entity).remove::<AnimationPlayer>();
                }
            }
        }
        // Which joints are driven by a body.
        let mut driven: HashMap<&'static str, Transform> = HashMap::default();
        for (index, bone) in rig.spec.bones.iter().enumerate() {
            if let Some(body) = rig.bodies.get(index).and_then(|b| bodies.get(*b).ok()) {
                driven.insert(bone.from, *body);
            }
        }
        let mut final_globals: HashMap<Entity, GlobalTransform> = HashMap::default();
        let order: Vec<&'static str> = rig.order.clone();
        for name in order {
            let entity = rig.joints[name];
            let Ok(parent) = parents.get(entity) else {
                continue;
            };
            let parent_entity = parent.parent();
            let parent_global = final_globals
                .get(&parent_entity)
                .copied()
                .or_else(|| globals.get(parent_entity).ok().copied())
                .unwrap_or_default();
            let Ok(mut local) = locals.get_mut(entity) else {
                continue;
            };
            let animated = *local;
            let target = if let Some(body) = driven.get(name) {
                let scale = globals
                    .get(entity)
                    .map_or(Vec3::ONE, |g| g.to_scale_rotation_translation().0);
                GlobalTransform::from(Transform {
                    translation: body.translation,
                    rotation: body.rotation,
                    scale,
                })
                .reparented_to(&parent_global)
            } else {
                rig.rest[name]
            };
            *local = Transform {
                translation: animated.translation.lerp(target.translation, weight),
                rotation: animated.rotation.slerp(target.rotation, weight),
                scale: animated.scale.lerp(target.scale, weight),
            };
            final_globals.insert(entity, parent_global.mul_transform(*local));
        }
    }
}

/// Names of the bones in a rig, for debugging.
pub fn bone_names(rig: &RagdollRig) -> Vec<String> {
    rig.spec.bones.iter().map(|b| String::from(b.from)).collect()
}
