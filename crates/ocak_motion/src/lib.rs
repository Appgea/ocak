//! Model-space locomotion helpers. Distances are metres and time is seconds.
use glam::{Quat, Vec3, Vec4};

/// Two rigid segments bend toward a pole. Returns the knee and reachable ankle.
pub fn two_bone(hip: Vec3, ankle: Vec3, pole: Vec3, upper: f32, lower: f32) -> (Vec3, Vec3) {
    assert!(upper > 0.0 && lower > 0.0);
    let delta = ankle - hip;
    let axis = delta.try_normalize().unwrap_or(Vec3::NEG_Y);
    let d = delta.length().clamp((upper - lower).abs(), upper + lower);
    if d < 1e-7 {
        return (hip + (pole - hip).normalize_or(Vec3::Z) * upper, hip);
    }
    let along = (upper * upper - lower * lower + d * d) / (2.0 * d);
    // Subtracting a nearly parallel projection can leave roundoff along the leg.
    // Use the bend plane so the knee offset stays perpendicular to the leg.
    let bend = delta
        .cross(pole - hip)
        .cross(axis)
        .normalize_or(axis.any_orthonormal_vector());
    let height = (upper * upper - along * along).max(0.0).sqrt();
    (hip + axis * along + bend * height, hip + axis * d)
}

/// Aim a +Z facing model with independent yaw and pitch limits in radians.
pub fn look_at(direction: Vec3, yaw_limit: f32, pitch_limit: f32) -> Quat {
    let horizontal = direction.x.hypot(direction.z);
    let yaw = direction.x.atan2(direction.z).clamp(-yaw_limit, yaw_limit);
    let pitch = direction
        .y
        .atan2(horizontal)
        .clamp(-pitch_limit, pitch_limit);
    Quat::from_rotation_y(yaw) * Quat::from_rotation_x(-pitch)
}

/// A quintic decay with the supplied initial offset and velocity and zero final derivatives.
pub fn inertial_offset(offset: Vec3, velocity: Vec3, time: f32, duration: f32) -> Vec3 {
    if time >= duration {
        return Vec3::ZERO;
    }
    let u = (time / duration).max(0.0);
    let tail = (1.0 - u).powi(3);
    tail * ((1.0 + 3.0 * u + 6.0 * u * u) * offset + (u + 3.0 * u * u) * duration * velocity)
}

/// Three planar future positions and headings, both feet, both foot velocities, hip velocity.
/// The last five vectors use xyz with zero padding. Rows and queries use character space.
pub type Feature = [Vec4; 8];

/// World-space planar controller pose. Yaw zero faces +Z.
#[derive(Clone, Copy, Debug)]
pub struct RootPose {
    pub position: Vec3,
    pub yaw: f32,
}

impl RootPose {
    /// Future displacement and heading in this root's horizontal frame.
    pub fn trajectory_to(self, future: Self) -> Vec4 {
        let local = Quat::from_rotation_y(-self.yaw) * (future.position - self.position);
        let turn = future.yaw - self.yaw;
        Vec4::new(local.x, local.z, turn.sin(), turn.cos())
    }
}

/// One uniformly sampled clip frame. Joint positions are in root space.
#[derive(Clone, Copy, Debug)]
pub struct ClipSample {
    pub root: RootPose,
    pub feet: [Vec3; 2],
    pub hip: Vec3,
}

impl ClipSample {
    /// Build a search row from consecutive poses and three future root samples.
    /// The caller samples within one clip and supplies unwrapped roots across loops.
    pub fn feature(self, next: Self, future: [RootPose; 3], dt: f32) -> Feature {
        assert!(dt > 0.0);
        let mut row = [Vec4::ZERO; 8];
        for (i, root) in future.into_iter().enumerate() {
            row[i] = self.root.trajectory_to(root);
        }
        for i in 0..2 {
            row[3 + i] = self.feet[i].extend(0.0);
            row[5 + i] = ((next.feet[i] - self.feet[i]) / dt).extend(0.0);
        }
        let travel =
            Quat::from_rotation_y(-self.root.yaw) * (next.root.position - self.root.position);
        let turn = Quat::from_rotation_y(next.root.yaw - self.root.yaw);
        row[7] = ((travel + turn * next.hip - self.hip) / dt).extend(0.0);
        row
    }
}

// Adjacent frames of a clip tend to be close in feature space.
const BLOCK: usize = 32;

/// Exact nearest-frame search. Equal distances choose the earliest database row.
pub struct Database {
    mean: Feature,
    scale: Feature,
    rows: Vec<Feature>,
    // The first block always establishes the initial best distance.
    bounds: Vec<(Feature, Feature)>,
}

impl Database {
    pub fn new(rows: &[Feature]) -> Self {
        assert!(!rows.is_empty());
        let mut mean = [Vec4::ZERO; 8];
        let mut variance = mean;
        for row in rows {
            for i in 0..8 {
                mean[i] += row[i];
            }
        }
        let count = rows.len() as f32;
        for m in &mut mean {
            *m /= count;
        }
        for row in rows {
            for i in 0..8 {
                let d = row[i] - mean[i];
                variance[i] += d * d;
            }
        }
        let scale = variance.map(|v| {
            Vec4::from_array(v.to_array().map(|x| {
                if x / count < 1e-6 {
                    0.0
                } else {
                    (x / count).sqrt().recip()
                }
            }))
        });
        let transform = |row: &Feature| std::array::from_fn(|i| (row[i] - mean[i]) * scale[i]);
        let rows: Vec<Feature> = rows.iter().map(transform).collect();
        let bounds = rows
            .chunks(BLOCK)
            .skip(1)
            .map(|block| {
                let mut low = block[0];
                let mut high = low;
                for row in &block[1..] {
                    for i in 0..8 {
                        low[i] = low[i].min(row[i]);
                        high[i] = high[i].max(row[i]);
                    }
                }
                (low, high)
            })
            .collect();
        Self {
            mean,
            scale,
            rows,
            bounds,
        }
    }

    pub fn nearest(&self, query: &Feature) -> usize {
        let q: Feature = std::array::from_fn(|i| (query[i] - self.mean[i]) * self.scale[i]);
        let mut best = (f32::INFINITY, 0);
        for (index, block) in self.rows.chunks(BLOCK).enumerate() {
            if index > 0 {
                let (low, high) = &self.bounds[index - 1];
                // Even the closest point in the box must beat the earlier frame.
                let mut gap = Vec4::ZERO;
                for i in 0..8 {
                    let d = q[i].max(low[i]).min(high[i]) - q[i];
                    gap += d * d;
                }
                if gap.element_sum() >= best.0 {
                    continue;
                }
            }
            for (offset, row) in block.iter().enumerate() {
                let mut distance = Vec4::ZERO;
                for i in 0..8 {
                    let d = row[i] - q[i];
                    distance += d * d;
                }
                let cost = distance.element_sum();
                if cost < best.0 {
                    best = (cost, index * BLOCK + offset);
                }
            }
        }
        best.1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bones_keep_length_at_reach_limits_and_pole_singularity() {
        for target in [Vec3::ZERO, Vec3::NEG_Y * 0.4, Vec3::NEG_Y * 8.0] {
            for (a, b) in [(0.4, 0.5), (0.5, 0.5)] {
                let (knee, foot) = two_bone(Vec3::ZERO, target, Vec3::NEG_Y, a, b);
                assert!((knee.length() - a).abs() < 1e-5);
                assert!((knee.distance(foot) - b).abs() < 1e-5);
                assert!((foot.length() - target.length().clamp((a - b).abs(), a + b)).abs() < 1e-5);
            }
        }
    }
    #[test]
    fn bones_keep_length_as_the_pole_crosses_an_oblique_leg() {
        let hip = Vec3::new(0.5, 1.0, -0.5);
        let leg = Vec3::new(0.25, -0.25, 0.25);
        let sideways = Vec3::new(1.0, 1.0, 0.0);
        let target = hip + leg;
        for offset in [0.0, 1e-6, -1e-6, 0.1, -0.1] {
            let pole = hip + leg * 0.5 + sideways * offset;
            for (a, b) in [(0.5, 0.5), (0.4, 0.5)] {
                let (knee, foot) = two_bone(hip, target, pole, a, b);
                let upper = hip.distance(knee);
                let lower = knee.distance(foot);
                assert!((upper - a).abs() < 1e-5, "{offset}: {upper}, {lower}");
                assert!((lower - b).abs() < 1e-5, "{offset}: {upper}, {lower}");
                assert!(target.distance(foot) < 1e-5);
                if offset != 0.0 {
                    assert!((knee - hip).dot(sideways) * offset > 0.0);
                }
            }
        }
    }

    #[test]
    fn query_normalizes_units_and_breaks_ties() {
        let row = |x, y| {
            let mut r = [Vec4::ZERO; 8];
            r[0] = Vec4::new(x, y, 0.0, 0.0);
            r
        };
        let db = Database::new(&[row(1000.0, 0.0), row(0.0, 1.0), row(0.0, 1.0)]);
        assert_eq!(db.nearest(&row(600.0, 0.9)), 1);
        assert_eq!(db.nearest(&row(1000.0, 0.0)), 0);
    }
    #[test]
    fn search_matches_every_frame_including_ties_and_a_short_last_block() {
        let feature = |x: f32| -> Feature {
            std::array::from_fn(|i| {
                let t = x * (i + 1) as f32;
                Vec4::new(t.sin(), t.cos(), x, 0.0)
            })
        };
        let mut rows: Vec<_> = (0..3 * BLOCK + 1).map(|i| feature(i as f32)).collect();
        rows[2 * BLOCK] = rows[1];
        let db = Database::new(&rows);
        assert_eq!(db.nearest(&rows[2 * BLOCK]), 1);
        assert_eq!(db.nearest(rows.last().unwrap()), rows.len() - 1);

        for step in -10..=2 * rows.len() as i32 {
            let query = feature(step as f32 * 0.5);
            let mut best = (f32::INFINITY, 0);
            for (index, row) in db.rows.iter().enumerate() {
                let mut distance = Vec4::ZERO;
                for i in 0..8 {
                    let d = row[i] - (query[i] - db.mean[i]) * db.scale[i];
                    distance += d * d;
                }
                let cost = distance.element_sum();
                if cost < best.0 {
                    best = (cost, index);
                }
            }
            assert_eq!(db.nearest(&query), best.1);
        }
    }

    #[test]
    fn decay_preserves_initial_velocity_and_ends_at_zero() {
        let x = Vec3::X;
        let v = -Vec3::X * 2.0;
        assert_eq!(inertial_offset(x, v, 0.0, 0.3), x);
        assert!(((inertial_offset(x, v, 0.0001, 0.3) - x) / 0.0001 - v).length() < 0.01);
        assert_eq!(inertial_offset(x, v, 0.3, 0.3), Vec3::ZERO);
    }
}
