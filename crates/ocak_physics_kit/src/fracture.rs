//! Pre-fractured walls and pillars.
//!
//! [`fracture_box`] cuts a box into Voronoi cells. It is plain geometry, so it can run once at
//! load time (or in a build script) and gives the same pieces for the same seed.
//! [`spawn_structure`] turns the cells into static physics pieces that hold together through
//! face contacts. A fast heavy body ([`Breaker`]) frees the pieces it hits, in exchange for its
//! energy. Pieces that lose their path to the ground fall. Freed pieces are [`Debris`]. They
//! sleep when they settle, and a [`DebrisBudget`] removes the oldest ones when there are too many.

use super::*;
use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};

/// One convex face of a cell.
#[derive(Clone, Debug)]
pub struct CellFace {
    /// Indices into [`Cell::vertices`], in winding order seen from outside.
    pub indices: Vec<u32>,
    /// Outward unit normal.
    pub normal: Vec3,
    /// The neighbouring cell on the other side, or `None` for a face on the outer box.
    pub neighbor: Option<usize>,
    /// Face area in square metres.
    pub area: f32,
}

/// One convex piece.
#[derive(Clone, Debug)]
pub struct Cell {
    /// Corner points, relative to [`Cell::center`].
    pub vertices: Vec<Vec3>,
    /// Faces.
    pub faces: Vec<CellFace>,
    /// Centre of mass in the box's frame.
    pub center: Vec3,
    /// Volume in cubic metres.
    pub volume: f32,
    /// Touches the bottom of the box. Anchors hold the structure up.
    pub anchor: bool,
}

/// A box cut into cells.
#[derive(Clone, Debug)]
pub struct Fracture {
    /// Box size in metres. The box is centred on the origin in x and z and sits on y = 0.
    pub size: Vec3,
    /// The cells.
    pub cells: Vec<Cell>,
}

fn next_random(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    (*state >> 8) as f32 / 16_777_216.0
}

/// Seeds for a jittered grid inside the box. `jitter` is 0 (regular grid) to 1 (anywhere in the
/// grid cell). Same arguments, same seeds.
pub fn jittered_seeds(size: Vec3, counts: [u32; 3], jitter: f32, seed: u32) -> Vec<Vec3> {
    let mut state = seed ^ 0x9e37_79b9;
    let mut seeds = Vec::new();
    let step = Vec3::new(
        size.x / counts[0] as f32,
        size.y / counts[1] as f32,
        size.z / counts[2] as f32,
    );
    for ix in 0..counts[0] {
        for iy in 0..counts[1] {
            for iz in 0..counts[2] {
                let jx = (next_random(&mut state) - 0.5) * jitter;
                let jy = (next_random(&mut state) - 0.5) * jitter;
                let jz = (next_random(&mut state) - 0.5) * jitter;
                seeds.push(Vec3::new(
                    -size.x * 0.5 + (ix as f32 + 0.5 + jx) * step.x,
                    (iy as f32 + 0.5 + jy) * step.y,
                    -size.z * 0.5 + (iz as f32 + 0.5 + jz) * step.z,
                ));
            }
        }
    }
    seeds
}

#[derive(Clone, Copy)]
struct Plane {
    normal: Vec3,
    offset: f32,
    neighbor: Option<usize>,
}

fn intersect(a: &Plane, b: &Plane, c: &Plane) -> Option<Vec3> {
    let det = a.normal.dot(b.normal.cross(c.normal));
    if det.abs() < 1e-6 {
        return None;
    }
    let point = (b.normal.cross(c.normal) * a.offset
        + c.normal.cross(a.normal) * b.offset
        + a.normal.cross(b.normal) * c.offset)
        / det;
    Some(point)
}

/// Cuts a box of `size` into one Voronoi cell per seed. Seeds must lie inside the box.
pub fn fracture_box(size: Vec3, seeds: &[Vec3]) -> Fracture {
    let half = Vec3::new(size.x * 0.5, 0.0, size.z * 0.5);
    let box_planes = [
        Plane { normal: Vec3::X, offset: half.x, neighbor: None },
        Plane { normal: Vec3::NEG_X, offset: half.x, neighbor: None },
        Plane { normal: Vec3::Y, offset: size.y, neighbor: None },
        Plane { normal: Vec3::NEG_Y, offset: 0.0, neighbor: None },
        Plane { normal: Vec3::Z, offset: half.z, neighbor: None },
        Plane { normal: Vec3::NEG_Z, offset: half.z, neighbor: None },
    ];
    let mut cells = Vec::with_capacity(seeds.len());
    for (i, &seed) in seeds.iter().enumerate() {
        // Nearest seeds first. A seed farther than twice the cell's radius cannot touch it, so
        // grow the set of cutting planes until that holds.
        let mut order: Vec<(f32, usize)> = seeds
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(j, other)| (other.distance(seed), j))
            .collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut count = 14.min(order.len());
        let (planes, corners) = loop {
            let mut planes = box_planes.to_vec();
            for &(_, j) in &order[..count] {
                let normal = (seeds[j] - seed).normalize();
                planes.push(Plane {
                    normal,
                    offset: normal.dot((seed + seeds[j]) * 0.5),
                    neighbor: Some(j),
                });
            }
            let mut corners: Vec<Vec3> = Vec::new();
            for a in 0..planes.len() {
                for b in (a + 1)..planes.len() {
                    for c in (b + 1)..planes.len() {
                        let Some(p) = intersect(&planes[a], &planes[b], &planes[c]) else {
                            continue;
                        };
                        if planes.iter().all(|pl| pl.normal.dot(p) <= pl.offset + 1e-4)
                            && !corners.iter().any(|q| q.distance_squared(p) < 1e-8)
                        {
                            corners.push(p);
                        }
                    }
                }
            }
            let radius = corners
                .iter()
                .map(|p| p.distance(seed))
                .fold(0.0_f32, f32::max);
            let needed = order.iter().take_while(|(d, _)| *d < 2.0 * radius + 1e-3).count();
            if needed <= count || count == order.len() {
                break (planes, corners);
            }
            count = needed.min(order.len());
        };
        if corners.len() < 4 {
            continue;
        }
        let mean = corners.iter().sum::<Vec3>() / corners.len() as f32;
        // Faces: corners lying on a plane, ordered around the plane's centre.
        let mut faces = Vec::new();
        for plane in &planes {
            let on: Vec<u32> = corners
                .iter()
                .enumerate()
                .filter(|(_, p)| (plane.normal.dot(**p) - plane.offset).abs() < 2e-4)
                .map(|(k, _)| k as u32)
                .collect();
            if on.len() < 3 {
                continue;
            }
            let centre = on.iter().map(|&k| corners[k as usize]).sum::<Vec3>() / on.len() as f32;
            let axis_u = plane.normal.any_orthonormal_vector();
            let axis_v = plane.normal.cross(axis_u);
            let mut ordered = on.clone();
            ordered.sort_by(|&p, &q| {
                let dp = corners[p as usize] - centre;
                let dq = corners[q as usize] - centre;
                dp.dot(axis_v)
                    .atan2(dp.dot(axis_u))
                    .total_cmp(&dq.dot(axis_v).atan2(dq.dot(axis_u)))
            });
            let mut area = 0.0;
            for k in 1..ordered.len() - 1 {
                let e1 = corners[ordered[k] as usize] - corners[ordered[0] as usize];
                let e2 = corners[ordered[k + 1] as usize] - corners[ordered[0] as usize];
                area += e1.cross(e2).dot(plane.normal) * 0.5;
            }
            if area.abs() < 1e-5 {
                continue;
            }
            if area < 0.0 {
                ordered.reverse();
            }
            faces.push(CellFace {
                indices: ordered,
                normal: plane.normal,
                neighbor: plane.neighbor,
                area: area.abs(),
            });
        }
        // Volume and centre of mass by cones from the mean point.
        let mut volume = 0.0;
        let mut moment = Vec3::ZERO;
        for face in &faces {
            let a = corners[face.indices[0] as usize];
            for k in 1..face.indices.len() - 1 {
                let b = corners[face.indices[k] as usize];
                let c = corners[face.indices[k + 1] as usize];
                let v = (a - mean).dot((b - mean).cross(c - mean)) / 6.0;
                volume += v;
                moment += (a + b + c + mean) * 0.25 * v;
            }
        }
        if volume < 1e-5 {
            continue;
        }
        let center = moment / volume;
        let anchor = faces
            .iter()
            .any(|f| f.neighbor.is_none() && f.normal == Vec3::NEG_Y && f.area > 1e-3);
        cells.push((
            i,
            Cell {
                vertices: corners.iter().map(|p| *p - center).collect(),
                faces,
                center,
                volume,
                anchor,
            },
        ));
    }
    // Neighbour indices refer to seeds. Remap them to positions in `cells`.
    let mut remap = vec![None; seeds.len()];
    for (position, (seed_index, _)) in cells.iter().enumerate() {
        remap[*seed_index] = Some(position);
    }
    let mut out: Vec<Cell> = cells.into_iter().map(|(_, c)| c).collect();
    for cell in &mut out {
        for face in &mut cell.faces {
            face.neighbor = face.neighbor.and_then(|j| remap[j]);
        }
    }
    Fracture { size, cells: out }
}

impl Cell {
    /// A flat-shaded mesh. Inner (cut) faces get a darker vertex colour. UVs are planar and
    /// continuous across pieces: `uv_per_metre` tiles per metre in the box's frame.
    pub fn mesh(&self, uv_per_metre: f32) -> Mesh {
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut uvs = Vec::new();
        let mut colors: Vec<[f32; 4]> = Vec::new();
        let mut indices = Vec::new();
        for face in &self.faces {
            let base = positions.len() as u32;
            let n = face.normal;
            let abs = n.abs();
            let inner = face.neighbor.is_some();
            for &k in &face.indices {
                let v = self.vertices[k as usize];
                let p = v + self.center;
                positions.push(v.to_array());
                normals.push(n.to_array());
                let uv = if abs.z >= abs.x && abs.z >= abs.y {
                    Vec2::new(p.x, p.y)
                } else if abs.x >= abs.y {
                    Vec2::new(p.z, p.y)
                } else {
                    Vec2::new(p.x, p.z)
                } * uv_per_metre;
                uvs.push(uv.to_array());
                colors.push(if inner {
                    [0.62, 0.60, 0.58, 1.0]
                } else {
                    [1.0, 1.0, 1.0, 1.0]
                });
            }
            for k in 1..face.indices.len() as u32 - 1 {
                indices.extend([base, base + k, base + k + 1]);
            }
        }
        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
            .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
            .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, colors)
            .with_inserted_indices(Indices::U32(indices));
        let _ = mesh.generate_tangents();
        mesh
    }

    /// A convex collider for this cell.
    pub fn collider(&self) -> Option<Collider> {
        Collider::convex_hull(&self.vertices)
    }
}

/// A built structure: the pieces and how they hold each other.
#[derive(Component, Debug)]
pub struct Structure {
    /// One entity per piece.
    pub pieces: Vec<Entity>,
    /// Neighbouring pieces by index.
    pub neighbors: Vec<Vec<usize>>,
    /// Pieces that rest on the ground.
    pub anchors: Vec<bool>,
    /// Pieces already freed.
    pub freed: Vec<bool>,
    /// Joules needed to free one cubic metre of piece.
    pub toughness: f32,
}

impl Structure {
    /// Number of pieces still holding.
    pub fn intact(&self) -> usize {
        self.freed.iter().filter(|f| !**f).count()
    }
}

/// Marks one piece of a structure.
#[derive(Component, Clone, Copy, Debug)]
pub struct StructurePiece {
    /// The structure entity.
    pub structure: Entity,
    /// Index in [`Structure::pieces`].
    pub index: usize,
    /// Volume in cubic metres.
    pub volume: f32,
    /// Mass in kilograms once freed.
    pub mass: f32,
}

/// A body that can break structures. Needs a [`Collider`] and mass.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct Breaker;

/// A piece that came loose.
#[derive(Component, Clone, Copy, Debug)]
pub struct Debris {
    /// Seconds since it was freed.
    pub age: f32,
    /// True while the piece ignores [`BREAKER_LAYER`] bodies, so the thing that broke it can
    /// drive through instead of stopping against its own debris.
    pub ghost: bool,
}

/// Collision layer for [`Breaker`] bodies. Put the breaker on it with
/// `CollisionLayers::new(BREAKER_LAYER, u32::MAX)`. Freshly broken pieces skip this layer for
/// [`GHOST_SECONDS`].
pub const BREAKER_LAYER: u32 = 1 << 3;

/// How long a new piece ignores breakers.
pub const GHOST_SECONDS: f32 = 0.45;

/// Keeps the number of loose pieces bounded.
#[derive(Resource, Clone, Copy, Debug)]
pub struct DebrisBudget {
    /// When more pieces than this exist, the oldest sleeping ones are removed first.
    pub max_pieces: usize,
    /// A piece must be older than this many seconds before it can be removed.
    pub min_age: f32,
}

impl Default for DebrisBudget {
    fn default() -> Self {
        Self {
            max_pieces: 160,
            min_age: 2.0,
        }
    }
}

/// How many pieces are loose, and how many of those are awake.
#[derive(Resource, Clone, Copy, Debug, Default)]
pub struct DebrisStats {
    /// Loose pieces now.
    pub total: usize,
    /// Of those, still moving.
    pub awake: usize,
    /// Pieces removed by the budget so far.
    pub removed: usize,
    /// Pieces freed so far.
    pub freed: usize,
}

/// Spawns every piece of a [`Fracture`] as a static body at `transform` and returns the
/// [`Structure`] entity. `density` is in kg/m³ (concrete is about 2400).
pub fn spawn_structure(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    material: Handle<StandardMaterial>,
    fracture: &Fracture,
    transform: Transform,
    density: f32,
    toughness: f32,
) -> Entity {
    let structure = commands.spawn(Transform::default()).id();
    let mut pieces = Vec::with_capacity(fracture.cells.len());
    for (index, cell) in fracture.cells.iter().enumerate() {
        let piece_transform = Transform {
            translation: transform.transform_point(cell.center),
            rotation: transform.rotation,
            scale: Vec3::ONE,
        };
        let mut piece = commands.spawn((
            RigidBody::Static,
            piece_transform,
            Mesh3d(meshes.add(cell.mesh(0.5))),
            MeshMaterial3d(material.clone()),
            ColliderDensity(density),
            StructurePiece {
                structure,
                index,
                volume: cell.volume,
                mass: cell.volume * density,
            },
            Friction::new(0.8),
            Restitution::new(0.05),
            LinearDamping(0.15),
            AngularDamping(0.4),
        ));
        if let Some(collider) = cell.collider() {
            piece.insert(collider);
        }
        pieces.push(piece.id());
    }
    let neighbors: Vec<Vec<usize>> = fracture
        .cells
        .iter()
        .map(|c| c.faces.iter().filter_map(|f| f.neighbor).collect())
        .collect();
    commands.entity(structure).insert(Structure {
        freed: vec![false; pieces.len()],
        anchors: fracture.cells.iter().map(|c| c.anchor).collect(),
        pieces,
        neighbors,
        toughness,
    });
    structure
}

/// Installs breaking, collapse and the debris budget. Needs [`OcakPhysicsPlugin`].
pub struct FracturePlugin;

impl Plugin for FracturePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<DebrisBudget>()
            .init_resource::<DebrisStats>()
            .add_systems(FixedUpdate, (break_on_impact, collapse, manage_debris).chain());
    }
}

#[allow(clippy::type_complexity)]
fn break_on_impact(
    mut commands: Commands,
    spatial: SpatialQuery,
    mut stats: ResMut<DebrisStats>,
    mut structures: Query<&mut Structure>,
    pieces: Query<(&StructurePiece, &Position)>,
    mut breakers: Query<
        (Entity, &Collider, &Position, &Rotation, &mut LinearVelocity, &ComputedMass),
        (With<Breaker>, Without<StructurePiece>),
    >,
    time: Res<Time>,
) {
    let dt = time.delta_secs();
    for (entity, collider, position, rotation, mut velocity, mass) in &mut breakers {
        let speed = velocity.length();
        if speed < 2.0 {
            continue;
        }
        let filter = SpatialQueryFilter::from_excluded_entities([entity]);
        // Look a few steps ahead, so pieces are free before the solver pushes against them.
        let ahead = position.0 + velocity.0 * dt * 3.0;
        let mut touched: Vec<(f32, Entity)> = spatial
            .shape_intersections(collider, ahead, rotation.0, &filter)
            .into_iter()
            .filter_map(|e| {
                pieces
                    .get(e)
                    .ok()
                    .map(|(_, p)| (p.0.distance_squared(position.0), e))
            })
            .collect();
        touched.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut energy = 0.5 * mass.value() * speed * speed;
        if !touched.is_empty() && std::env::var_os("OCAK_FRACTURE_LOG").is_some() {
            std::eprintln!("breaker speed {speed:.1} energy {energy:.0} touches {}", touched.len());
        }
        let direction = velocity.0 / speed;
        let mut newly: Vec<(Entity, usize, Entity)> = Vec::new();
        for (_, e) in touched {
            let Ok((piece, _)) = pieces.get(e) else {
                continue;
            };
            let Ok(mut structure) = structures.get_mut(piece.structure) else {
                continue;
            };
            if structure.freed[piece.index] {
                continue;
            }
            // Cost to free this piece: its volume times the toughness.
            let cost = structure.toughness * piece.volume.max(0.02);
            if energy < cost {
                continue;
            }
            energy -= cost;
            structure.freed[piece.index] = true;
            stats.freed += 1;
            // The piece is thrown forward at a share of the breaker's speed.
            let share = mass.value() / (mass.value() + piece.mass);
            commands.entity(e).insert((
                RigidBody::Dynamic,
                LinearVelocity(direction * speed * share * 0.7),
                Debris {
                    age: 0.0,
                    ghost: true,
                },
                CollisionLayers::new(1u32, !BREAKER_LAYER),
            ));
            newly.push((piece.structure, piece.index, e));
        }
        // Cracks run out from the hit: the neighbours of broken pieces also come loose, for up
        // to a third of what the breaker has left, two rings deep.
        let mut crack = energy * 0.33;
        for _ in 0..2 {
            let mut next = Vec::new();
            for &(structure_entity, index, source) in &newly {
                let Ok(mut structure) = structures.get_mut(structure_entity) else {
                    continue;
                };
                let origin = pieces.get(source).map(|(_, p)| p.0).unwrap_or(position.0);
                for j in structure.neighbors[index].clone() {
                    if structure.freed[j] {
                        continue;
                    }
                    let other = structure.pieces[j];
                    let Ok((other_piece, other_position)) = pieces.get(other) else {
                        continue;
                    };
                    let cost = structure.toughness * other_piece.volume.max(0.02);
                    if crack < cost {
                        continue;
                    }
                    crack -= cost;
                    energy -= cost;
                    structure.freed[j] = true;
                    stats.freed += 1;
                    let outward = (other_position.0 - origin).normalize_or_zero();
                    commands.entity(other).insert((
                        RigidBody::Dynamic,
                        LinearVelocity((direction * 0.5 + outward * 0.5) * speed * 0.3),
                        Debris {
                            age: 0.0,
                            ghost: true,
                        },
                        CollisionLayers::new(1u32, !BREAKER_LAYER),
                    ));
                    next.push((structure_entity, j, other));
                }
            }
            newly = next;
        }
        // The breaker pays for what it broke: its kinetic energy drops by the total cost.
        let new_speed = (2.0 * energy / mass.value()).max(0.0).sqrt();
        velocity.0 = direction * new_speed;
    }
}

/// Frees every piece that no longer has a chain of intact pieces down to the ground.
fn collapse(
    mut commands: Commands,
    mut stats: ResMut<DebrisStats>,
    mut structures: Query<&mut Structure, Changed<Structure>>,
) {
    for mut structure in &mut structures {
        let count = structure.pieces.len();
        let mut held = vec![false; count];
        let mut stack: Vec<usize> = (0..count)
            .filter(|&i| structure.anchors[i] && !structure.freed[i])
            .collect();
        for &i in &stack {
            held[i] = true;
        }
        while let Some(i) = stack.pop() {
            for &j in &structure.neighbors[i] {
                if !held[j] && !structure.freed[j] {
                    held[j] = true;
                    stack.push(j);
                }
            }
        }
        let mut changed = false;
        for i in 0..count {
            if !held[i] && !structure.freed[i] {
                changed = true;
                stats.freed += 1;
                commands
                    .entity(structure.pieces[i])
                    .insert((
                        RigidBody::Dynamic,
                        Debris {
                            age: 0.0,
                            ghost: false,
                        },
                    ));
            }
        }
        if changed {
            structure.freed = held.iter().map(|h| !h).collect();
        }
    }
}

#[allow(clippy::type_complexity)]
fn manage_debris(
    mut commands: Commands,
    budget: Res<DebrisBudget>,
    mut stats: ResMut<DebrisStats>,
    time: Res<Time>,
    mut debris: Query<(Entity, &mut Debris, &Position, Has<Sleeping>)>,
) {
    let dt = time.delta_secs();
    let mut all: Vec<(Entity, f32, bool)> = Vec::new();
    for (entity, mut d, position, asleep) in &mut debris {
        d.age += dt;
        if d.ghost && d.age > GHOST_SECONDS {
            d.ghost = false;
            commands.entity(entity).insert(CollisionLayers::default());
        }
        if position.0.y < -30.0 {
            commands.entity(entity).despawn();
            stats.removed += 1;
            continue;
        }
        all.push((entity, d.age, asleep));
    }
    stats.total = all.len();
    stats.awake = all.iter().filter(|d| !d.2).count();
    if all.len() > budget.max_pieces {
        // Sleeping pieces first, oldest first.
        all.sort_by(|a, b| b.2.cmp(&a.2).then(b.1.total_cmp(&a.1)));
        let excess = all.len() - budget.max_pieces;
        for (entity, age, _) in all.into_iter().filter(|d| d.1 >= budget.min_age).take(excess) {
            let _ = age;
            commands.entity(entity).despawn();
            stats.removed += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;

    fn wall() -> Fracture {
        let size = Vec3::new(8.0, 4.0, 0.7);
        fracture_box(size, &jittered_seeds(size, [10, 5, 1], 0.7, 7))
    }

    #[test]
    fn cells_fill_the_box() {
        let fracture = wall();
        let volume: f32 = fracture.cells.iter().map(|c| c.volume).sum();
        let expected = 8.0 * 4.0 * 0.7;
        std::println!("{} cells, volume {volume} of {expected}", fracture.cells.len());
        assert_eq!(fracture.cells.len(), 50);
        assert!((volume - expected).abs() < expected * 0.01, "volume {volume}");
    }

    #[test]
    fn same_seed_same_pieces() {
        let a = wall();
        let b = wall();
        let key = |f: &Fracture| {
            f.cells
                .iter()
                .map(|c| (c.center.to_array().map(f32::to_bits), c.vertices.len()))
                .collect::<std::vec::Vec<_>>()
        };
        assert_eq!(key(&a), key(&b));
    }

    #[test]
    fn neighbours_are_mutual_and_bottom_row_is_anchored() {
        let fracture = wall();
        for (i, cell) in fracture.cells.iter().enumerate() {
            for face in &cell.faces {
                if let Some(j) = face.neighbor {
                    assert!(
                        fracture.cells[j].faces.iter().any(|f| f.neighbor == Some(i)),
                        "{i} -> {j} is not mutual"
                    );
                }
            }
        }
        let anchors = fracture.cells.iter().filter(|c| c.anchor).count();
        assert!((8..=14).contains(&anchors), "{anchors} anchors");
    }

    #[test]
    fn a_pillar_has_a_convex_collider_per_cell() {
        let size = Vec3::new(1.2, 5.0, 1.2);
        let pillar = fracture_box(size, &jittered_seeds(size, [2, 6, 2], 0.6, 3));
        assert!(pillar.cells.len() >= 20);
        for cell in &pillar.cells {
            assert!(cell.collider().is_some());
        }
    }
}
