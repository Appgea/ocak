//! Run the character benchmark without creating a renderer.
#[allow(dead_code)]
#[path = "../../../examples/animation/motion/actor.rs"]
mod actor;
#[path = "../../../examples/animation/motion/bench.rs"]
mod bench;

fn main() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/ocak_motion/walk.bin");
    let bytes = std::fs::read(path).expect("Run python ocak/bake_motion.py");
    bench::cpu_bench(&actor::Library::load(&bytes));
}
