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
    println!("{} database frames; search {:.3} us/query; 100 characters {:.4} ms/character ({:.3} ms/tick)",lib.frames.len(),start.elapsed().as_secs_f64()*1e6/3000.0,per,100.0*per);
}
