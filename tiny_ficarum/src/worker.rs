use crate::nnet::*;
use crate::tokenizer::*;
use crate::tokenset::*;
use rand::random;
use std::path::Path;
use std::sync::Arc;
use std::thread;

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
    let mut net = NeuralNet::new(prng);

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

#[inline(always)]
fn eval_loss(net: &mut NeuralNet, dataset: &[u64; 256]) -> u32 {
    let mut total_err: u32 = 0;
    let mut ptr: u8 = 0;

    for _ in 0..32 {
        let mut window = [0u64; 8];
        for i in 0..8 {
            window[i] = dataset[ptr.wrapping_add(i as u8) as usize];
        }

        let target: u64 = dataset[ptr.wrapping_add(8) as usize];
        let out: u64 = net.full_forward(window);

        let pred_k = out.count_ones().clamp(1, 53) as i32;
        let targ_k = target.count_ones() as i32;
        total_err += pred_k.abs_diff(targ_k);

        ptr = ptr.wrapping_add(8);
    }

    total_err
}

pub fn run_worker() {
    train_mt(4, 10000, 16);
}

pub fn train_mt(
    num_threads: usize,
    generations_per_thread: u64,
    mutation_rate: u64,
) -> (NeuralNet, u32) {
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

    let dataset = Arc::new(data_arr);
    let mut handles = Vec::with_capacity(num_threads);

    for tid in 0..num_threads {
        let dataset = Arc::clone(&dataset);
        handles.push(thread::spawn(move || {
            let mut prng: u64 = random::<u64>()
                ^ (tid as u64).wrapping_mul(
                    0b1001_1110_0011_0111_0111_1001_1011_1001_0111_1111_0100_1010_0111_1100_0001_0101,
                );

            let mut best_net = NeuralNet::new(prng);
            let mut best_loss = eval_loss(&mut best_net, &dataset);

            for generation in 0..generations_per_thread {
                let mut candidate = best_net;

                prng = candidate.mutate(prng, mutation_rate);

                let cand_loss = eval_loss(&mut candidate, &dataset);

                if cand_loss <= best_loss {
                    best_net = candidate;
                    best_loss = cand_loss;
                }

                if best_loss == 0 {
                    println!("thread {tid} reached 0 loss at gen {generation}");
                    break;
                }
            }

            (best_net, best_loss)
        }));
    }

    let mut winner: Option<(NeuralNet, u32)> = None;
    for h in handles {
        let (net, loss) = h.join().expect("worker thread panicked");
        println!("worker finished with loss: {loss}");
        match winner {
            None => winner = Some((net, loss)),
            Some((_, w_loss)) if loss < w_loss => winner = Some((net, loss)),
            _ => {}
        }
    }

    winner.expect("num_threads must be at least 1")
}
