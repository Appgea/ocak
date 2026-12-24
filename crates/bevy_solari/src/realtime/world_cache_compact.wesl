import package::realtime::world_cache_query::WORLD_CACHE_EMPTY_CELL;
import package::realtime::bindings::{
    world_cache,
};

enable wgpu_ray_query;

@group(2) @binding(0) var<storage, read_write> world_cache_active_cells_dispatch: vec3<u32>;

// Dispatch is fixed at WORLD_CACHE_SIZE / 1024 = 1024 workgroups for the
// per-block passes and 1 workgroup for the block scan. With 256 lanes and 4
// contiguous cells per lane, one workgroup still covers exactly one 1024-cell
// block and the block scan still covers all 1024 blocks.
// w1: per-lane active counts (256); w2: group totals (16); w3: exclusive
// prefix inside each 16-lane group (256).
var<workgroup> w1: array<u32, 256u>;
var<workgroup> w2: array<u32, 16u>;
var<workgroup> w3: array<u32, 256u>;

@compute @workgroup_size(1024, 1, 1)
fn decay_world_cache(@builtin(global_invocation_id) global_id: vec3<u32>) {
    var life = world_cache.life[global_id.x];
    if life > 0u {
        life -= 1u;
        world_cache.life[global_id.x] = life;

        if life == 0u {
            world_cache.checksums[global_id.x] = WORLD_CACHE_EMPTY_CELL;
            world_cache.radiance[global_id.x] = vec4(0.0);
            world_cache.luminance_deltas[global_id.x] = 0.0;
        }
    }
}

/// Exclusive prefix sum of the 256 lane counts in `w1`, returned per lane.
/// Two workgroup barriers: the first 16 lanes each serially scan 16 lane
/// counts into `w3` (exclusive inside the group) and `w2` (group totals);
/// after the second barrier every lane adds the totals of the groups before
/// its own. Work-efficient (O(1) adds per element), no subgroups.
fn scan_lane_sums_exclusive(t: u32) -> u32 {
    workgroupBarrier();
    if t < 16u {
        let first_lane = t * 16u;
        var running = 0u;
        for (var i = 0u; i < 16u; i++) {
            let lane_sum = w1[first_lane + i];
            w3[first_lane + i] = running;
            running += lane_sum;
        }
        w2[t] = running;
    }
    workgroupBarrier();
    var prefix = w3[t];
    let group = t >> 4u;
    for (var g = 0u; g < group; g++) {
        prefix += w2[g];
    }
    return prefix;
}

@compute @workgroup_size(256, 1, 1)
fn compact_world_cache_single_block(
    @builtin(global_invocation_id) invocation_id: vec3<u32>,
    @builtin(local_invocation_index) t: u32,
) {
    // 4 contiguous cells per lane: lane t of workgroup b owns cells
    // b * 1024 + t * 4 .. b * 1024 + t * 4 + 3, in the original order.
    let cell = invocation_id.x * 4u;
    let active0 = world_cache.life[cell] != 0u;
    let active1 = world_cache.life[cell + 1u] != 0u;
    let active2 = world_cache.life[cell + 2u] != 0u;
    let active3 = world_cache.life[cell + 3u] != 0u;

    w1[t] = u32(active0) + u32(active1) + u32(active2) + u32(active3);
    let lane_offset = scan_lane_sums_exclusive(t);

    // Block-local exclusive prefix for the 4 cells, in order.
    let offset0 = lane_offset;
    let offset1 = offset0 + u32(active0);
    let offset2 = offset1 + u32(active1);
    let offset3 = offset2 + u32(active2);

    // Inactive cells do not need `a`, except the last cell of every 1024-cell
    // block (lane 255), whose `a` value `compact_world_cache_blocks` always
    // reads. Every active cell gets a fresh `a`; the write pass reads `a` only
    // for active cells.
    if active0 { world_cache.a[cell] = offset0; }
    if active1 { world_cache.a[cell + 1u] = offset1; }
    if active2 { world_cache.a[cell + 2u] = offset2; }
    if active3 || t == 255u { world_cache.a[cell + 3u] = offset3; }
}

@compute @workgroup_size(256, 1, 1)
fn compact_world_cache_blocks(@builtin(local_invocation_index) t: u32) {
    // 4 contiguous block indices per lane; 256 lanes cover all 1024 blocks.
    let block = t * 4u;

    // Input for block index k is the active count of block k - 1, and 0 for
    // block 0 (matches the old `w1[0] = 0; w1[k] = a[k*1024-1] + active`).
    var input0 = 0u;
    if block != 0u {
        let last_cell = block * 1024u - 1u;
        input0 = world_cache.a[last_cell] + u32(world_cache.life[last_cell] != 0u);
    }
    let last1 = (block + 1u) * 1024u - 1u;
    let input1 = world_cache.a[last1] + u32(world_cache.life[last1] != 0u);
    let last2 = (block + 2u) * 1024u - 1u;
    let input2 = world_cache.a[last2] + u32(world_cache.life[last2] != 0u);
    let last3 = (block + 3u) * 1024u - 1u;
    let input3 = world_cache.a[last3] + u32(world_cache.life[last3] != 0u);

    w1[t] = input0 + input1 + input2 + input3;
    let lane_offset = scan_lane_sums_exclusive(t);

    // Inclusive sum of the shifted inputs up to index k is the exclusive
    // prefix of active cells in blocks 0..k-1, i.e. `b[k]`.
    let offset0 = lane_offset + input0;
    let offset1 = offset0 + input1;
    let offset2 = offset1 + input2;
    let offset3 = offset2 + input3;
    world_cache.b[block] = offset0;
    world_cache.b[block + 1u] = offset1;
    world_cache.b[block + 2u] = offset2;
    world_cache.b[block + 3u] = offset3;
}

@compute @workgroup_size(1024, 1, 1)
fn compact_world_cache_write_active_cells(
    @builtin(global_invocation_id) cell_id: vec3<u32>,
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) thread_index: u32,
) {
    let cell_active = world_cache.life[cell_id.x] != 0u;

    if cell_active {
        let compacted_index = world_cache.a[cell_id.x] + world_cache.b[workgroup_id.x];
        world_cache.active_cell_indices[compacted_index] = cell_id.x;
    }

    if thread_index == 1023u && workgroup_id.x == 1023u {
        let active_cell_count =
            world_cache.a[cell_id.x] + world_cache.b[workgroup_id.x] + u32(cell_active);
        world_cache.active_cells_count = active_cell_count;
        world_cache_active_cells_dispatch = vec3((active_cell_count + 63u) / 64u, 1u, 1u);
    }
}
