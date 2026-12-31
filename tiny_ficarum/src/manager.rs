use crate::loss::*;
use crate::nnet::NeuralNet;
use crate::nnet::*;
use crate::tokenizer::tokenize;
use crate::tokenizer::*;
use crate::tokenset::Token;
use rand::random;
use std::fs;
use std::io::{Read, Write};
use std::mem::size_of;
use std::net::TcpListener;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::thread;

const CHAMP_PATH: &str = "../models/tiny_ficarum.bin";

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
                println!("[MANAGER] Loaded previous champion from {CHAMP_PATH}");
                return net;
            }
            Err(e) => {
                eprintln!("[MANAGER] Failed to load {CHAMP_PATH} ({e}); starting fresh");
            }
        }
    }
    Box::new(NeuralNet::new(seed))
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

struct ArenaState {
    champion: Box<NeuralNet>,
    champion_loss: u32,
    matches_played: u64,
}

pub fn run_manager(bind_addr: &str) {
    ensure_models_dir();
    let dataset = Arc::new(load_dataset());

    let mut init_net = load_or_init_champion(random::<u64>());
    let init_loss = eval_loss(&mut init_net, &dataset);

    let arena = Arc::new(Mutex::new(ArenaState {
        champion: init_net,
        champion_loss: init_loss,
        matches_played: 0,
    }));

    println!("[MANAGER] Arena listening on {bind_addr} | initial champ loss: {init_loss}");

    loop {
        let mut challenger = match NeuralNet::recv_tcp(bind_addr) {
            Ok(net) => net,
            Err(e) => {
                eprintln!("[MANAGER] recv_tcp error ({e}); retrying...");
                continue;
            }
        };

        let verified_loss = eval_loss(&mut challenger, &dataset);

        let champ_to_send = {
            let mut state = arena.lock().expect("arena mutex poisoned");
            state.matches_played += 1;

            if verified_loss < state.champion_loss {
                state.champion = challenger;
                state.champion_loss = verified_loss;

                if let Err(e) = state.champion.save(CHAMP_PATH) {
                    eprintln!("[ARENA] Failed to save champion to {CHAMP_PATH}: {e}");
                } else {
                    println!(
                        "[ARENA] NEW CHAMPION saved to {CHAMP_PATH}! match #{} | loss: {}",
                        state.matches_played, verified_loss
                    );
                }
            } else if state.matches_played % 10 == 0 {
                println!(
                    "[ARENA] match #{} | challenger {} lost to champ {}",
                    state.matches_played, verified_loss, state.champion_loss
                );
            }

            state.champion.clone()
        };

        /*
        if let Err(e) = champ_to_send.send_tcp(worker_reply_addr) {
            eprintln!("[MANAGER] Failed to send champion to {worker_reply_addr}: {e}");
        }*/
    }
}
