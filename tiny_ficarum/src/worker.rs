use crate::loss::*;
use crate::nnet::NeuralNet;
use crate::tokenizer::{decode_token, token_to_bitmask, tokenize};
use crate::tokenset::Token;
use rand::random;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::thread;

const CHAMP_PATH: &str = "../models/champion.bin";
const REWIRE_RATE_U8: u8 = 64;

pub fn run_expecteds() {
    let raw_dataset: String = std::fs::read_to_string(Path::new("../datasets/tinyset.txt"))
        .expect("Failed to read dataset file!");
    let tok_dataset: Vec<Token> = tokenize(&raw_dataset);
    let mut dataset: Vec<u64> = Vec::with_capacity(tok_dataset.len());
    for tok in tok_dataset {
        dataset.push(token_to_bitmask(tok));
    }
    assert_eq!(dataset.len(), 256, "Expected 256 tokens for u8 wrap-around");

    let mut dataset_ptr: u8 = 0;

    let mut prng: u64 = random();
    let mut net = Box::new(NeuralNet::new(prng));

    loop {
        let mut window = [0u64; 8];
        for i in 0..8 {
            window[i] = dataset[dataset_ptr.wrapping_add(i as u8) as usize];
        }

        let target: u64 = dataset[dataset_ptr.wrapping_add(8) as usize];
        let expected_tok: Token = decode_token(target);

        prng = net.mutate(prng, 16);
        let out: u64 = net.full_forward(window);
        let output: Token = decode_token(out);

        println!("got {:?}, expected {:?}", output, expected_tok);

        dataset_ptr = dataset_ptr.wrapping_add(8);
    }
}

fn ensure_models_dir() {
    if let Some(parent) = Path::new(CHAMP_PATH).parent() {
        let _ = fs::create_dir_all(parent);
    }
}

fn load_dataset() -> [u64; 256] {
    let raw_dataset: String = std::fs::read_to_string(Path::new("../datasets/tinyset.txt"))
        .expect("Failed to read dataset file!");
    let tok_dataset: Vec<Token> = tokenize(&raw_dataset);
    assert_eq!(
        tok_dataset.len(),
        256,
        "Expected 256 tokens for u8 wrap-around"
    );

    let mut data_arr = [0u64; 256];
    for (i, tok) in tok_dataset.into_iter().enumerate() {
        data_arr[i] = token_to_bitmask(tok);
    }
    data_arr
}

fn load_or_init_champion(seed: u64) -> Box<NeuralNet> {
    if Path::new(CHAMP_PATH).exists() {
        match NeuralNet::load(CHAMP_PATH) {
            Ok(net) => {
                println!("[WORKER] Loaded previous champion from {CHAMP_PATH}");
                return net;
            }
            Err(e) => {
                eprintln!("[WORKER] Failed to load {CHAMP_PATH} ({e}); starting fresh");
            }
        }
    }
    Box::new(NeuralNet::new(seed))
}

#[inline(always)]
fn eval_loss(net: &mut NeuralNet, dataset: &[u64; 256]) -> u32 {
    let mut total_err: u32 = 0;

    for chunk_idx in 0..32 {
        let base = chunk_idx * 8;
        let window: [u64; 8] = dataset[base..base + 8].try_into().unwrap();
        let target: u64 = dataset[(base + 8) & 255];

        let out: u64 = net.full_forward(window);

        let pred_k = out.count_ones().clamp(1, 53) as i32;
        let targ_k = target.count_ones() as i32;
        total_err += pred_k.abs_diff(targ_k);
    }

    total_err
}

pub fn run_worker(manager_addr: &str, generations_per_thread: u64) {
    ensure_models_dir();
    let dataset = Arc::new(load_dataset());

    let active_mask: u64 = dataset.iter().fold(0u64, |acc, &w| acc | w);

    let num_threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let mut seed_net: Box<NeuralNet> = load_or_init_champion(random::<u64>());
    let mut seed_loss = eval_loss(&mut seed_net, &dataset);
    let mut mutation_rate: u64 = 16;

    println!("[WORKER] Manager: {manager_addr} | threads: {num_threads} | start loss: {seed_loss}");

    loop {
        let shared_seed: Arc<NeuralNet> = Arc::from(seed_net);
        let mut handles = Vec::with_capacity(num_threads);

        for tid in 0..num_threads {
            let dataset = Arc::clone(&dataset);
            let local_seed = Arc::clone(&shared_seed);
            let local_loss = seed_loss;
            let local_mut_rate = mutation_rate;

            handles.push(thread::spawn(move || {
                let mut t_prng: u64 = random::<u64>()
                    ^ (tid as u64).wrapping_mul(
                        0b1001_1110_0011_0111_0111_1001_1011_1001_0111_1111_0100_1010_0111_1100_0001_0101,
                    );

                let mut best_net: Box<NeuralNet> = Box::new((*local_seed).clone());
                let mut candidate: Box<NeuralNet> = Box::new((*local_seed).clone());
                let mut best_loss = local_loss;

                for generation in 0..generations_per_thread {
                    if (generation & 1) == 0 {
                        let (next_rng, deltas) =
                            best_net.tessellate_step(t_prng, active_mask, REWIRE_RATE_U8);
                        t_prng = next_rng;
                        let cand_loss = eval_loss(&mut best_net, &dataset);

                        if cand_loss <= best_loss {
                            best_loss = cand_loss;
                        } else {
                            best_net.rollback_tessellation(deltas);
                        }
                    } else {
                        candidate.clone_from(&best_net);
                        t_prng = candidate.mutate(t_prng, local_mut_rate);
                        let cand_loss = eval_loss(&mut candidate, &dataset);

                        if cand_loss <= best_loss {
                            std::mem::swap(&mut best_net, &mut candidate);
                            best_loss = cand_loss;
                        }
                    }

                    if tid == 0 && generation > 0 && generation % 1000 == 0 {
                        if let Err(e) = best_net.save(CHAMP_PATH) {
                            eprintln!("[WORKER] Checkpoint save failed: {e}");
                        }
                    }

                    if best_loss == 0 {
                        break;
                    }
                }

                (best_net, best_loss)
            }));
        }

        drop(shared_seed);

        let (local_best_net, local_best_loss) = handles
            .into_iter()
            .map(|h| h.join().expect("worker thread panicked"))
            .min_by_key(|&(_, loss)| loss)
            .expect("num_threads must be >= 1");

        if local_best_loss < seed_loss {
            mutation_rate = 16;
        } else {
            mutation_rate = (mutation_rate + 12).min(100);
        }

        seed_net = local_best_net;
        seed_loss = local_best_loss;

        if let Err(e) = seed_net.send_tcp(manager_addr) {
            eprintln!("[WORKER] Failed to send challenger ({e}); continuing locally");
        } else {
            println!(
                "[WORKER] Sent local best (loss={local_best_loss}) | next_mut_rate={mutation_rate}"
            );
        }

        if seed_loss == 0 {
            let _ = seed_net.save(CHAMP_PATH);
            println!("[WORKER] Local champion hit 0 loss! Saved to {CHAMP_PATH}");
            break;
        }
    }
}
