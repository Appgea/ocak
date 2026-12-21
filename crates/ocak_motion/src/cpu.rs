//! Run the character benchmark without creating a renderer.
#[allow(dead_code)]
#[path = "../../../examples/animation/motion/actor.rs"]
mod actor;
#[path = "../../../examples/animation/motion/bench.rs"]
mod bench;

fn main() {
    if std::env::args().any(|arg| arg == "--motion") {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/ocak_motion/locomotion.bin");
        let bytes = std::fs::read(path).expect("Run python ocak/bake_locomotion.py");
        let library = actor::Library::locomotion(&bytes);
        bench::cpu_bench(&library);
        bench::speed_change_skate(&library);
        bench::uneven_ground_skate(&library);
        return;
    }
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/ocak_motion/walk.bin");
    let bytes = std::fs::read(path).expect("Run python ocak/bake_motion.py");
    bench::cpu_bench(&actor::Library::load(&bytes));
}
