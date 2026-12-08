use std::{env, hint::black_box, time::Instant};

const ROWS: usize = 4096;
const BATCH: usize = 32;

fn scan(state: &[u8], shift: usize, queries: usize) -> u64 {
    let mask = state.len() - 1;
    let mut total = 0_u64;
    for q in 0..queries {
        let mut i = ((q * 2243 + 17) & (ROWS - 1)) << shift;
        let mut found = 0;
        while found < BATCH {
            if state[i] == 1 {
                total += (i >> shift) as u64;
                found += 1;
            }
            i = (i + 1) & mask;
        }
    }
    total
}

fn main() {
    let args: Vec<_> = env::args().collect();
    let shift: usize = args[1].parse().unwrap();
    let queries: usize = args[2].parse().unwrap();
    assert!(shift == 0 || shift == 6);
    let mut state = vec![0_u8; ROWS << shift];
    for row in 0..ROWS {
        state[row << shift] = if row % 5 != 0 { 1 } else { 2 };
    }
    black_box(scan(&state, shift, 256));
    let start = Instant::now();
    let checksum = scan(&state, shift, queries);
    let ns = start.elapsed().as_nanos();
    println!("{{\"ns\":{ns},\"checksum\":{checksum}}}");
}
