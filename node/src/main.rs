use std::path::Path;

use input_method::input;
use krak_net_ml::{
    fs_net_helpers::*,
    ternary_ml::{TrinarizedAttentionLayer, TrinarizedLeakySpikingLayer, TrinarizedSpikingLayer},
};
use rand::random;

const NUM_SYMS: usize = 29;

const fn make_embeddings() -> [u32; NUM_SYMS] {
    let mut table = [0u32; NUM_SYMS];
    let mut state: u64 = 1234567890123456789;
    let mut sym = 0;

    while sym < NUM_SYMS {
        let mut bits: u32 = 0b0000_0000_0000_0000_1111_1111_1111_1111;
        let mut i: u32 = 31;
        while i > 0 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let j = ((state >> 32) as u32) % (i + 1);

            let bi = (bits >> i) & 1;
            let bj = (bits >> j) & 1;
            let diff = bi ^ bj;
            bits ^= (diff << i) | (diff << j);

            i -= 1;
        }
        table[sym] = bits;
        sym += 1;
    }

    table
}

const CHAR_EMBEDDINGS: [u32; NUM_SYMS] = make_embeddings();

#[inline(always)]
fn byte_to_bits_u32(byte: u8) -> u32 {
    let b = byte & !0b0010_0000;
    let idx = b.wrapping_sub(b'A');
    let sym = if (byte < 128) & (idx < 26) {
        idx as usize
    } else if byte == b' ' {
        26
    } else if byte == b'.' {
        27
    } else {
        28
    };
    CHAR_EMBEDDINGS[sym]
}

#[inline(always)]
fn bits_u32_to_byte(bits: u32) -> u8 {
    let mut best_sym = 28usize;
    let mut best_dist = u32::MAX;
    let mut sym = 0;

    while sym < NUM_SYMS {
        let d = (bits ^ CHAR_EMBEDDINGS[sym]).count_ones();
        if d < best_dist {
            best_dist = d;
            best_sym = sym;
        }
        sym += 1;
    }

    if best_sym < 26 {
        b'A' + best_sym as u8
    } else if best_sym == 26 {
        b' '
    } else if best_sym == 27 {
        b'.'
    } else {
        b'?'
    }
}

pub fn bits_to_chars(packed: u64) -> [char; 2] {
    let c0 = bits_u32_to_byte(packed as u32) as char;
    let c1 = bits_u32_to_byte((packed >> 32) as u32) as char;
    [c0, c1]
}

pub fn bits_to_bytes(packed: u64) -> [u8; 2] {
    [
        bits_u32_to_byte(packed as u32),
        bits_u32_to_byte((packed >> 32) as u32),
    ]
}

pub fn input_window_to_bits(ch_buf: [u8; 8]) -> [u64; 4] {
    let c0 = byte_to_bits_u32(ch_buf[0]) as u64;
    let c1 = byte_to_bits_u32(ch_buf[1]) as u64;
    let c2 = byte_to_bits_u32(ch_buf[2]) as u64;
    let c3 = byte_to_bits_u32(ch_buf[3]) as u64;
    let c4 = byte_to_bits_u32(ch_buf[4]) as u64;
    let c5 = byte_to_bits_u32(ch_buf[5]) as u64;
    let c6 = byte_to_bits_u32(ch_buf[6]) as u64;
    let c7 = byte_to_bits_u32(ch_buf[7]) as u64;

    [
        c0 | (c1 << 32),
        c2 | (c3 << 32),
        c4 | (c5 << 32),
        c6 | (c7 << 32),
    ]
}

const MAX_SEQ: usize = 64;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct NueralNet {
    l0: TrinarizedSpikingLayer<4, 256, 4>,        // 256 -> 256
    l1: TrinarizedAttentionLayer<4, 512, 8>,      // 256 -> 512
    l2: TrinarizedLeakySpikingLayer<8, 1024, 16>, // 512 -> 1024
    l3: TrinarizedSpikingLayer<16, 512, 8>,       // 1024 -> 512
    l4: TrinarizedSpikingLayer<8, 256, 4>,        // 512 -> 256
    l5: TrinarizedSpikingLayer<4, 64, 1>,         // 256 -> 64

    l1_hist: [[u64; 4]; MAX_SEQ],
    l1_pos: usize,
    l1_len: usize,
}

impl NueralNet {
    fn new(mut seed: u64) -> Self {
        Self {
            l0: TrinarizedSpikingLayer::new(&mut seed),
            l1: TrinarizedAttentionLayer::new(&mut seed),
            l2: TrinarizedLeakySpikingLayer::new(&mut seed),
            l3: TrinarizedSpikingLayer::new(&mut seed),
            l4: TrinarizedSpikingLayer::new(&mut seed),
            l5: TrinarizedSpikingLayer::new(&mut seed),

            l1_hist: [[0_u64; 4]; MAX_SEQ],
            l1_pos: 0,
            l1_len: 0,
        }
    }

    fn save<P: AsRef<std::path::Path>>(&self, path: P) -> std::io::Result<()> {
        save_to_file(path, self)
    }

    fn load<P: AsRef<std::path::Path>>(path: P) -> std::io::Result<Box<Self>> {
        load_from_file(path)
    }

    fn send_tcp(&self, addr: &str) -> std::io::Result<()> {
        send_over_tcp(addr, self)
    }

    fn recv_tcp(bind_addr: &str) -> std::io::Result<Box<Self>> {
        recv_over_tcp(bind_addr)
    }

    #[inline(always)]
    pub fn reset_history(&mut self) {
        self.l1_pos = 0;
        self.l1_len = 0;
    }

    pub fn full_forward(&mut self, inputs: [u64; 4]) -> u64 {
        let mut buf0_256 = [0_u64; 4];
        let mut buf0_512 = [0_u64; 8];
        let mut buf0_1024 = [0_u64; 16];
        let mut buf0_64 = [0_u64; 1];

        // l0: 256 -> 256
        self.l0.forward(&inputs, &mut buf0_256);
        for i in 0..4 {
            buf0_256[i] ^= inputs[i];
        }
        let skip_256 = buf0_256;

        self.l1_hist[self.l1_pos] = buf0_256;
        self.l1_pos = (self.l1_pos + 1) & (MAX_SEQ - 1);
        self.l1_len = (self.l1_len + 1).min(MAX_SEQ);

        // l1: 256 -> 512
        self.l1
            .forward(&buf0_256, &self.l1_hist[..self.l1_len], &mut buf0_512);
        for i in 0..8 {
            buf0_512[i] ^= skip_256[i & 3];
        }
        let skip_512 = buf0_512;

        // l2: 512 -> 1024
        self.l2.forward(&buf0_512, &mut buf0_1024);
        for i in 0..16 {
            buf0_1024[i] ^= skip_512[i & 7];
        }

        // l3: 1024 -> 512
        self.l3.forward(&buf0_1024, &mut buf0_512);
        for i in 0..8 {
            buf0_512[i] ^= skip_512[i];
        }

        // l4: 512 -> 256
        self.l4.forward(&buf0_512, &mut buf0_256);
        for i in 0..4 {
            buf0_256[i] ^= skip_256[i];
        }

        // l5: 256 -> 64
        self.l5.forward(&buf0_256, &mut buf0_64);

        buf0_64[0]
    }

    fn full_mutate(&mut self, prng: u64, mutation_rate: u64) {
        self.l0.mutate(prng, mutation_rate);
        self.l1.mutate(prng, mutation_rate);
        self.l2.mutate(prng, mutation_rate);
        self.l3.mutate(prng, mutation_rate);
        self.l4.mutate(prng, mutation_rate);
        self.l5.mutate(prng, mutation_rate);
    }
}

#[inline(always)]
fn eval_dataset(net: &mut NueralNet, data: &[u8], end: usize) -> u32 {
    net.reset_history();
    let mut err: u32 = 0;
    let mut seen = [0u64; 32];
    let mut seen_len: usize = 0;
    let mut dups: u32 = 0;

    let mut inputs: [u64; 4] = input_window_to_bits([
        data[0], data[1], data[2], data[3], data[4], data[5], data[6], data[7],
    ]);

    let mut i = 8;
    while i <= end {
        let w = &data[i..i + 8];
        let expected: [u64; 4] =
            input_window_to_bits([w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]]);
        let out: u64 = net.full_forward(inputs);
        err += (out ^ expected[0]).count_ones();

        let mut is_dup = false;
        let mut s = 0;
        while s < seen_len {
            if (seen[s] ^ out).count_ones() <= 4 {
                is_dup = true;
                break;
            }
            s += 1;
        }
        if is_dup {
            dups += 1;
        } else if seen_len < seen.len() {
            seen[seen_len] = out;
            seen_len += 1;
        }

        inputs = expected;
        i += 8;
    }

    // Allow up to 2 legitimate repeats in the dataset before penalizing mode collapse
    err + dups.saturating_sub(2) * 16
}

pub fn main() {
    let champion_path = std::path::Path::new("../champions/maleficarum.bin");
    let dataset: Vec<u8> = std::fs::read(std::path::Path::new("../datasets/shiplog.txt"))
        .expect("Failed to read dataset!");

    if dataset.len() < 16 {
        return;
    }

    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    let mut champions: Vec<NueralNet> = Vec::with_capacity(num_threads * 2);
    for _ in 0..num_threads * 2 {
        champions.push(NueralNet::new(random()));
    }

    println!("Manager or Worker: ");
    let cli_input = input().trim().to_string();
    if cli_input.eq_ignore_ascii_case("Worker") {
        println!("Manager IP addr (e.g. 192.168.0.10:7878): ");
        let manager_ip_addr: String = input().trim().to_string();

        if let Ok(super_champ) = NueralNet::load(champion_path) {
            champions[0] = *super_champ;
            println!(
                "[WORKER] Loaded super champion from {}",
                champion_path.display()
            );
        } else {
            println!("[WORKER] No saved champion found, starting fresh");
        }

        println!("Working.. sending to {}", manager_ip_addr);

        let end = dataset.len() - 8;

        loop {
            for _gen in 0..4096 {
                std::thread::scope(|s| {
                    for pair in champions.chunks_exact_mut(2) {
                        let data = &dataset;

                        s.spawn(move || {
                            let mut net0 = pair[0];
                            let mut net1 = pair[1];
                            let net0_err = eval_dataset(&mut net0, data, end);
                            let net1_err = eval_dataset(&mut net1, data, end);

                            let (mut winner, winner_err) = if net0_err < net1_err {
                                (net0, net0_err)
                            } else {
                                (net1, net1_err)
                            };

                            pair[0] = winner;
                            let mutation_rate = (winner_err >> 3).max(1) as u64;
                            winner.full_mutate(random(), mutation_rate);
                            pair[1] = winner;
                        });
                    }
                });
            }

            let (best_err, best_idx) = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(num_threads);

                for (pair_idx, pair) in champions.chunks_exact(2).enumerate() {
                    let data = &dataset;
                    handles.push(s.spawn(move || {
                        let mut net0 = pair[0];
                        let mut net1 = pair[1];
                        let net0_err = eval_dataset(&mut net0, data, end);
                        let net1_err = eval_dataset(&mut net1, data, end);

                        let base = pair_idx * 2;
                        if net0_err < net1_err {
                            (net0_err, base)
                        } else {
                            (net1_err, base + 1)
                        }
                    }));
                }

                handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .min_by_key(|&(err, _)| err)
                    .unwrap()
            });

            let best_net = champions[best_idx];
            match best_net.send_tcp(&manager_ip_addr) {
                Ok(()) => println!("[WORKER] sent! err={best_err} -> {manager_ip_addr}"),
                Err(e) => eprintln!("[WORKER] send_tcp FAILED to {manager_ip_addr}: {e}"),
            }
            best_net
                .save(Path::new("../champions/best_net.bin"))
                .unwrap_or_default();
        }
    } else {
        // Manager
        println!("Bind addr (e.g. 0.0.0.0:7878): ");
        let bind_addr: String = input().trim().to_string();
        println!("\nlan IP: {}", get_lan_ip().expect("Lan ip fetch failed!"));
        let end = dataset.len() - 8;

        let arena_size = (num_threads * 2).max(2);
        let mut arena: Vec<NueralNet> = Vec::with_capacity(arena_size);
        let mut arena_errs: Vec<u32> = vec![u32::MAX; arena_size];

        println!(
            "[MANAGER] Starting up | bind='{}' | arena_size={} | dataset_len={} | eval_end={}",
            bind_addr,
            arena_size,
            dataset.len(),
            end
        );

        match NueralNet::load(champion_path) {
            Ok(super_champ) => {
                arena.push(*super_champ);
                println!(
                    "[SEED] Loaded super champion from {} ({}/{})",
                    champion_path.display(),
                    arena.len(),
                    arena_size
                );
            }
            Err(e) => {
                println!(
                    "[SEED] No super champion loaded from {} ({e})",
                    champion_path.display()
                );
            }
        }

        while arena.len() < arena_size {
            println!(
                "[SEED] Waiting on '{}' for net {}/{}...",
                bind_addr,
                arena.len() + 1,
                arena_size
            );
            let t0 = std::time::Instant::now();
            match NueralNet::recv_tcp(&bind_addr) {
                Ok(net) => {
                    let dt = t0.elapsed();
                    arena.push(*net);
                    println!(
                        "[SEED] Received net {}/{} in {:?} (arena_len={})",
                        arena.len(),
                        arena_size,
                        dt,
                        arena.len()
                    );
                }
                Err(e) => {
                    eprintln!(
                        "[SEED] recv_tcp ERROR after {:?}: {e} (retrying...)",
                        t0.elapsed()
                    );
                }
            }
        }

        println!(
            "[EVAL] Running initial arena evaluation across {} threads...",
            arena_size / 2
        );
        let init_t0 = std::time::Instant::now();
        let initial_errs = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(arena_size / 2);
            for (pair_idx, pair) in arena.chunks_exact_mut(2).enumerate() {
                let data = &dataset;
                handles.push(s.spawn(move || {
                    let mut net0 = pair[0];
                    let mut net1 = pair[1];
                    let e0 = eval_dataset(&mut net0, data, end);
                    let e1 = eval_dataset(&mut net1, data, end);
                    (pair_idx * 2, e0, e1)
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });

        for (base, e0, e1) in initial_errs {
            arena_errs[base] = e0;
            arena_errs[base + 1] = e1;
            println!(
                "[EVAL] Pair slots [{}, {}] -> errs=({}, {})",
                base,
                base + 1,
                e0,
                e1
            );
        }
        println!(
            "[EVAL] Initial eval complete in {:?} | arena_errs={:?}",
            init_t0.elapsed(),
            arena_errs
        );

        let mut global_best_err = u32::MAX;
        let mut recv_count: u64 = 0;
        let mut err_count: u64 = 0;
        let mut accepted_count: u64 = 0;
        let mut rejected_count: u64 = 0;

        loop {
            println!(
                "[RECV] Listening on '{}' (ok={} err={} accepted={} rejected={} best={})...",
                bind_addr, recv_count, err_count, accepted_count, rejected_count, global_best_err
            );
            let recv_t0 = std::time::Instant::now();
            let mut challenger = match NueralNet::recv_tcp(&bind_addr) {
                Ok(b) => {
                    recv_count += 1;
                    println!(
                        "[RECV] #{} received OK in {:?}",
                        recv_count,
                        recv_t0.elapsed()
                    );
                    *b
                }
                Err(e) => {
                    err_count += 1;
                    eprintln!(
                        "[RECV] ERROR #{} after {:?}: {e}",
                        err_count,
                        recv_t0.elapsed()
                    );
                    continue;
                }
            };

            let eval_t0 = std::time::Instant::now();
            let challenger_err = eval_dataset(&mut challenger, &dataset, end);
            let eval_dt = eval_t0.elapsed();

            let mut best_idx = 0;
            let mut worst_idx = 0;
            for i in 1..arena_size {
                if arena_errs[i] < arena_errs[best_idx] {
                    best_idx = i;
                }
                if arena_errs[i] > arena_errs[worst_idx] {
                    worst_idx = i;
                }
            }

            println!(
                "[CHALLENGER #{}] err={} (eval {:?}) | arena best=[{}]:{} worst=[{}]:{}",
                recv_count,
                challenger_err,
                eval_dt,
                best_idx,
                arena_errs[best_idx],
                worst_idx,
                arena_errs[worst_idx]
            );

            let mut accepted = false;
            if challenger_err < arena_errs[worst_idx] {
                let old_worst = arena_errs[worst_idx];
                arena[worst_idx] = challenger;
                arena_errs[worst_idx] = challenger_err;
                accepted_count += 1;
                accepted = true;

                println!(
                    "[ARENA] ACCEPTED #{} into slot {} ({} -> {})",
                    recv_count, worst_idx, old_worst, challenger_err
                );

                if challenger_err < arena_errs[best_idx] {
                    println!(
                        "[ARENA] Challenger #{} beat arena best! slot {} ({}) -> slot {} ({})",
                        recv_count, best_idx, arena_errs[best_idx], worst_idx, challenger_err
                    );
                    best_idx = worst_idx;
                }
            } else {
                rejected_count += 1;
                println!(
                    "[ARENA] REJECTED #{} (err={} >= worst={})",
                    recv_count, challenger_err, arena_errs[worst_idx]
                );
            }

            if accepted {
                let (new_worst_idx, &new_worst_err) = arena_errs
                    .iter()
                    .enumerate()
                    .max_by_key(|&(_, &e)| e)
                    .unwrap();

                if new_worst_idx != best_idx {
                    arena[new_worst_idx] = arena[best_idx];
                    arena_errs[new_worst_idx] = arena_errs[best_idx];
                    println!(
                        "[ELITISM] Overwrote worst slot {} (err={}) with best slot {} (err={})",
                        new_worst_idx, new_worst_err, best_idx, arena_errs[best_idx]
                    );
                }
            }

            let cur_best_err = arena_errs[best_idx];
            println!(
                "[ARENA] Post-update errs={:?} | cur_best={} (global_best={})",
                arena_errs, cur_best_err, global_best_err
            );

            if cur_best_err < global_best_err {
                global_best_err = cur_best_err;
                let mut best_net = arena[best_idx];
                best_net.reset_history();

                let w: [u8; 8] = dataset[..8].try_into().unwrap();
                let first_inputs = input_window_to_bits(w);
                let first_expected: u64 = (byte_to_bits_u32(dataset[8]) as u64)
                    | ((byte_to_bits_u32(dataset[9]) as u64) << 32);
                let best_out = best_net.full_forward(first_inputs);

                let [i0, i1] = bits_to_chars(first_inputs[0]);
                let [i2, i3] = bits_to_chars(first_inputs[1]);
                let [i4, i5] = bits_to_chars(first_inputs[2]);
                let [i6, i7] = bits_to_chars(first_inputs[3]);
                let [e0, e1] = bits_to_chars(first_expected);
                let [o0, o1] = bits_to_chars(best_out);

                println!("--- NEW CHAMPION (recv #{}) ---", recv_count);
                println!("Input:    {i0}{i1}{i2}{i3}{i4}{i5}{i6}{i7}");
                println!("Expected: {e0}{e1}");
                println!("Output:   {o0}{o1} (total dataset err: {global_best_err})");

                let save_t0 = std::time::Instant::now();
                best_net
                    .save(champion_path)
                    .expect("Failed to write best net!");
                println!(
                    "[SAVE] Wrote {} in {:?}",
                    champion_path.display(),
                    save_t0.elapsed()
                );
            }
        }
    }
}
