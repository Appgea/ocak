use glam::{Quat, Vec3, Vec4};
use ocak_motion::{inertial_offset, look_at, two_bone, ClipSample, Database, Feature, RootPose};
use std::f32::consts::PI;

pub const DT: f32 = 1.0 / 60.0;
pub const HORIZONS: [f32; 3] = [0.2, 0.4, 0.6];
pub const BONES: usize = 19;
pub const NAMES: [&str; BONES] = [
    "Skeleton_torso_joint_1",
    "leg_joint_R_1",
    "leg_joint_R_2",
    "leg_joint_R_3",
    "leg_joint_R_5",
    "leg_joint_L_1",
    "leg_joint_L_2",
    "leg_joint_L_3",
    "leg_joint_L_5",
    "Skeleton_torso_joint_2",
    "torso_joint_3",
    "Skeleton_arm_joint_R",
    "Skeleton_arm_joint_R__2_",
    "Skeleton_arm_joint_R__3_",
    "Skeleton_arm_joint_L__4_",
    "Skeleton_arm_joint_L__3_",
    "Skeleton_arm_joint_L__2_",
    "Skeleton_neck_joint_1",
    "Skeleton_neck_joint_2",
];
pub const PARENT: [usize; BONES] = [
    0, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 12, 10, 14, 15, 10, 17,
];

#[derive(Clone, Copy, Default)]
pub struct Joint {
    pub p: Vec3,
    pub r: Quat,
}
pub type Pose = [Joint; BONES];

fn interpolate(a: &Pose, b: &Pose, t: f32) -> Pose {
    std::array::from_fn(|i| Joint {
        p: a[i].p.lerp(b[i].p, t),
        r: a[i].r.slerp(b[i].r, t),
    })
}

fn local(model: &Pose) -> Pose {
    let mut result = *model;
    for i in 1..BONES {
        let parent = model[PARENT[i]];
        result[i].p = parent.r.inverse() * (model[i].p - parent.p);
        result[i].r = parent.r.inverse() * model[i].r;
    }
    result
}

fn global(local: &Pose) -> Pose {
    let mut pose = *local;
    for i in 1..BONES {
        let parent = pose[PARENT[i]];
        pose[i].p = parent.p + parent.r * local[i].p;
        pose[i].r = parent.r * local[i].r;
    }
    pose
}

fn angular_delta(a: Quat, b: Quat) -> Vec3 {
    let d = a * b.inverse();
    (if d.w < 0.0 { -d } else { d }).to_scaled_axis()
}

pub fn ground(z: f32) -> (f32, Vec3) {
    if z < 1.5 {
        return (0.0, Vec3::Y);
    }
    if z < 3.5 {
        return ((z - 1.5) * 0.22, Vec3::new(0.0, 1.0, -0.22).normalize());
    }
    let step = ((z - 4.1) / 0.42).floor() as i32 + 1;
    (0.44 + step.clamp(0, 6) as f32 * 0.09, Vec3::Y)
}

fn course_ray(origin: Vec3, direction: Vec3, max: f32) -> Option<(f32, Vec3)> {
    debug_assert_eq!(direction, Vec3::NEG_Y);
    if origin.x.abs() > 0.825 || !(-4.0..12.0).contains(&origin.z) {
        return None;
    }
    let (height, normal) = ground(origin.z);
    let distance = origin.y - height;
    (0.0..=max)
        .contains(&distance)
        .then_some((distance, normal))
}

pub fn path(t: f32) -> (Vec3, f32) {
    let z = 0.72 * t - 0.16 * (1.15 * t).sin();
    let x = 0.28 * (0.8 * z).sin();
    (Vec3::new(x, 0.0, z), (0.224 * (0.8 * z).cos()).atan())
}

fn clip_root(speed: f32, turn: f32, t: f32) -> RootPose {
    let a = turn * t;
    let (x, z) = if turn.abs() < 1e-5 {
        (0.0, speed * t)
    } else {
        (speed * (1.0 - a.cos()) / turn, speed * a.sin() / turn)
    };
    RootPose {
        position: Vec3::new(x, 0.0, z),
        yaw: a,
    }
}

pub struct Library {
    pub frames: Vec<Pose>,
    features: Vec<Feature>,
    next: Vec<usize>,
    pub db: Database,
    pub clip_starts: Vec<usize>,
    sole: f32,
    pub flat_feet: [Quat; 2],
}

impl Library {
    pub fn load(bytes: &[u8]) -> Self {
        assert_eq!(
            bytes.len(),
            120 * BONES * 7 * 4,
            "Run python ocak/bake_motion.py"
        );
        let mut values = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()));
        let mut take = || values.next().unwrap();
        let base: Vec<Pose> = (0..120)
            .map(|_| {
                std::array::from_fn(|_| Joint {
                    p: Vec3::new(take(), take(), take()),
                    r: Quat::from_xyzw(take(), take(), take(), take()).normalize(),
                })
            })
            .collect();
        let flat_feet = [base[6][3].r, base[66][7].r];
        let mut frames = Vec::new();
        let mut features = Vec::new();
        let mut next = Vec::new();
        for count in [156usize, 120, 96] {
            for turn in [-0.38, 0.0, 0.38] {
                let start = frames.len();
                let speed = 0.78 * 120.0 / count as f32;
                let sample = |i: usize| {
                    let phase = (i % count) as f32 * 120.0 / count as f32;
                    let j = phase.floor() as usize;
                    interpolate(&base[j], &base[(j + 1) % 120], phase.fract())
                };
                for i in 0..count {
                    let pose = sample(i);
                    let following = sample(i + 1);
                    let t = i as f32 * DT;
                    let sample_joints = |pose: &Pose, time| ClipSample {
                        root: clip_root(speed, turn, time),
                        feet: [pose[3].p, pose[7].p],
                        hip: pose[0].p,
                    };
                    let row = sample_joints(&pose, t).feature(
                        sample_joints(&following, t + DT),
                        HORIZONS.map(|h| clip_root(speed, turn, t + h)),
                        DT,
                    );
                    frames.push(local(&pose));
                    features.push(row);
                    next.push(start + (i + 1) % count);
                }
            }
        }
        let db = Database::new(&features);
        Self {
            frames,
            features,
            next,
            db,
            clip_starts: Vec::new(),
            sole: 0.089,
            flat_feet,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Offset {
    p: Vec3,
    v: Vec3,
    r: Vec3,
    w: Vec3,
}

#[derive(Clone)]
pub struct Actor {
    pub frame: usize,
    pub chosen: usize,
    pub pose: Pose,
    pub root: Vec3,
    pub yaw: f32,
    pub weights: [f32; 2],
    anchors: [Vec3; 2],
    planted: [bool; 2],
    plant_facing: [Quat; 2],
    released: [bool; 2],
    pelvis: f32,
    previous: Pose,
    current: Pose,
    offsets: [Offset; BONES],
    age: f32,
    tick: usize,
    pub last_query: Feature,
}

impl Actor {
    pub fn new(lib: &Library, frame: usize) -> Self {
        let current = lib.frames[frame];
        Self {
            frame,
            chosen: frame,
            pose: global(&current),
            root: Vec3::ZERO,
            yaw: 0.0,
            weights: [0.0; 2],
            anchors: [Vec3::ZERO; 2],
            planted: [false; 2],
            plant_facing: [Quat::IDENTITY; 2],
            released: [false; 2],
            pelvis: 0.0,
            previous: current,
            current,
            offsets: [Offset::default(); BONES],
            age: 1.0,
            tick: 0,
            last_query: lib.features[frame],
        }
    }

    pub fn step(&mut self, lib: &Library, t: f32) {
        let (root, yaw) = path(t);
        let future = HORIZONS.map(|h| path(t + h));
        self.drive(lib, root + Vec3::Y * ground(root.z).0, yaw,
            (path(t + DT).0 - root) / DT, future, None, DT,
            Vec3::new((t * 1.1).sin(), 0.18, 1.0), course_ray);
    }

    pub fn drive(&mut self, lib: &Library, root: Vec3, yaw: f32, velocity: Vec3,
        future: [(Vec3, f32); 3], forced: Option<usize>, dt: f32, gaze: Vec3,
        ray: impl Fn(Vec3, Vec3, f32) -> Option<(f32, Vec3)>) {
        let facing = Quat::from_rotation_y(yaw);
        self.root = root;
        self.yaw = yaw;
        let mut next = lib.next[self.frame];
        let boundary = lib.clip_starts.partition_point(|&i| i <= next)
            != lib.clip_starts.partition_point(|&i| i <= self.frame);
        if self.tick.is_multiple_of(6) || forced.is_some() || boundary {
            let mut query = lib.features[next];
            for (j, (p, a)) in future.into_iter().enumerate() {
                let d = facing.inverse() * (p - root);
                query[j] = Vec4::new(d.x, d.z, (a - yaw).sin(), (a - yaw).cos());
            }
            if self.tick > 0 {
                let current = global(&self.current);
                let previous = global(&self.previous);
                for (j, bone) in [3, 7].into_iter().enumerate() {
                    let velocity = (current[bone].p - previous[bone].p) / DT;
                    query[3 + j] = (current[bone].p + velocity * DT).extend(0.0);
                    query[5 + j] = velocity.extend(0.0);
                }
                let travel = facing.inverse() * velocity;
                query[7] = ((current[0].p - previous[0].p) / DT + travel).extend(0.0);
            }
            self.last_query = query;
            let chosen = forced.unwrap_or_else(|| lib.db.nearest(&query));
            let new_clip = lib.clip_starts.partition_point(|&i| i <= next)
                != lib.clip_starts.partition_point(|&i| i <= chosen);
            let switch = chosen != next && (forced.is_some() || new_clip || chosen.abs_diff(next) > 4);
            self.chosen = if switch { chosen } else { next };
            if switch || boundary {
                next = chosen;
                let incoming = &lib.frames[chosen];
                let after = &lib.frames[lib.next[chosen]];
                for i in 0..BONES {
                    let p = self.current[i];
                    let prev = self.previous[i];
                    self.offsets[i] = Offset {
                        p: p.p - incoming[i].p,
                        v: (p.p - prev.p - after[i].p + incoming[i].p) / DT,
                        r: angular_delta(p.r, incoming[i].r),
                        w: (angular_delta(p.r, prev.r) - angular_delta(after[i].r, incoming[i].r))
                            / DT,
                    };
                }
                self.age = 0.0;
            }
        }
        self.previous = self.current;
        self.frame = next;
        self.current = lib.frames[next];
        for (i, p) in self.current.iter_mut().enumerate() {
            let o = self.offsets[i];
            p.p += inertial_offset(o.p, o.v, self.age, 0.18);
            p.r = Quat::from_scaled_axis(inertial_offset(o.r, o.w, self.age, 0.18)) * p.r;
        }
        self.age += dt;
        self.tick += 1;
        self.pose = global(&self.current);
        self.ground_feet(lib, facing, ray);
        let gaze = look_at(gaze, PI / 5.0, PI / 9.0);
        self.rotate_branch(9, Quat::IDENTITY.slerp(gaze, 0.25));
        self.rotate_branch(17, Quat::IDENTITY.slerp(gaze, 0.75));
    }

    fn rotate_branch(&mut self, bone: usize, rotation: Quat) {
        let origin = self.pose[bone].p;
        for i in bone..BONES {
            let mut ancestor = i;
            while ancestor > bone {
                ancestor = PARENT[ancestor];
            }
            if ancestor == bone {
                self.pose[i].p = origin + rotation * (self.pose[i].p - origin);
                self.pose[i].r = rotation * self.pose[i].r;
            }
        }
    }

    fn ground_feet(
        &mut self,
        lib: &Library,
        facing: Quat,
        ray_cast_normal: impl Fn(Vec3, Vec3, f32) -> Option<(f32, Vec3)>,
    ) {
        let mut targets = [Vec3::ZERO; 2];
        let mut normals = [Vec3::Y; 2];
        let mut drop = 0.0_f32;
        for (i, bone) in [3, 7].into_iter().enumerate() {
            let ankle = self.pose[bone].p;
            let world = self.root + facing * ankle;
            if ankle.y > lib.sole + 0.057 {
                self.released[i] = false;
            }
            if self.planted[i] {
                let mut anchor = self.anchors[i];
                anchor.y += lib.sole;
                let hip = self.root + facing * self.pose[bone - 2].p - Vec3::Y * 0.10;
                let reach = self.pose[bone - 2].p.distance(self.pose[bone - 1].p)
                    + self.pose[bone - 1].p.distance(ankle);
                if hip.distance(anchor) > reach - 0.01 {
                    self.released[i] = true;
                }
            }
            let contact =
                !self.released[i] && ankle.y < lib.sole + if self.planted[i] { 0.057 } else { 0.024 };
            if contact && !self.planted[i] {
                self.anchors[i] = world;
                self.plant_facing[i] = facing;
                let origin = world + Vec3::Y * 0.35;
                if let Some((distance, _)) = ray_cast_normal(origin, Vec3::NEG_Y, 0.9) {
                    self.anchors[i].y = origin.y - distance;
                }
            }
            self.planted[i] = contact;
            self.weights[i] += (f32::from(contact) - self.weights[i]) * 0.42;
            // Finish settling before the full-support interval starts.
            let lock = (self.weights[i] / 0.95).min(1.0);
            let mut hit = world.lerp(self.anchors[i], lock);
            let origin = Vec3::new(hit.x, world.y + 0.35, hit.z);
            let Some((distance, normal)) = ray_cast_normal(origin, Vec3::NEG_Y, 0.9) else {
                self.planted[i] = false;
                self.weights[i] *= 0.58;
                targets[i] = ankle;
                continue;
            };
            let height = origin.y - distance;
            let weight = self.weights[i];
            hit.y = height + lib.sole + (ankle.y - lib.sole).max(0.0) * (1.0 - weight);
            targets[i] = facing.inverse() * (hit - self.root);
            normals[i] = facing.inverse() * normal;
            let hip = self.pose[bone - 2].p;
            let reach = hip.distance(self.pose[bone - 1].p) + self.pose[bone - 1].p.distance(ankle);
            let d = targets[i] - hip;
            let available = (reach * reach - d.x * d.x - d.z * d.z).max(0.0).sqrt();
            drop = drop.min(d.y + available - 0.005);
        }
        let lowest_reachable = drop.max(-0.15);
        self.pelvis = (self.pelvis + (lowest_reachable - self.pelvis) * 0.38).min(lowest_reachable);
        for p in &mut self.pose {
            p.p.y += self.pelvis;
        }
        for (i, ankle) in [3, 7].into_iter().enumerate() {
            let hip = ankle - 2;
            let knee = ankle - 1;
            let a = self.pose[hip].p;
            let b = self.pose[knee].p;
            let c = self.pose[ankle].p;
            let (k, f) = two_bone(
                a,
                targets[i],
                b + Vec3::Z * 0.015,
                a.distance(b),
                b.distance(c),
            );
            let upper = Quat::from_rotation_arc((b - a).normalize(), (k - a).normalize());
            self.rotate_branch(hip, upper);
            let lower =
                Quat::from_rotation_arc((self.pose[ankle].p - k).normalize(), (f - k).normalize());
            self.rotate_branch(knee, lower);
            let flat = Quat::from_rotation_arc(Vec3::Y, normals[i]) * facing.inverse() * self.plant_facing[i] * lib.flat_feet[i];
            let angle =
                self.pose[ankle].r.slerp(flat, (self.weights[i] / 0.95).min(1.0)) * self.pose[ankle].r.inverse();
            self.rotate_branch(ankle, angle);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn replay_keeps_feet_still_during_full_contact() {
        let bytes = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../assets/ocak_motion/walk.bin"
        ))
        .unwrap();
        let lib = Library::load(&bytes);
        let mut a = Actor::new(&lib, 0);
        let mut b = a.clone();
        let mut hits = [0; 3];
        let mut max_error = 0.0_f32;
        for tick in 0..600 {
            let time = tick as f32 * DT;
            a.step(&lib, time);
            b.step(&lib, time);
            assert_eq!(a.frame, b.frame);
            for (i, bone) in [3, 7].into_iter().enumerate() {
                let foot = a.root + Quat::from_rotation_y(a.yaw) * a.pose[bone].p;
                assert!(foot.is_finite());
                if a.weights[i] > 0.99 {
                    let zone = if foot.z < 1.5 {
                        0
                    } else if foot.z < 3.5 {
                        1
                    } else {
                        2
                    };
                    hits[zone] += 1;
                    let desired = Vec3::new(
                        a.anchors[i].x,
                        ground(a.anchors[i].z).0 + 0.089,
                        a.anchors[i].z,
                    );
                    max_error = max_error.max(foot.distance(desired));
                }
            }
        }
        println!("full-contact samples {hits:?}; peak ankle target error {max_error:.4} m");
        assert!(hits.iter().all(|n| *n > 0));
        assert!(max_error < 0.015);
    }
}

include!("locomotion.rs");
