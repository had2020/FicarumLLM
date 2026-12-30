use crate::nnet::NeuralNet;
use crate::tokenizer::{decode_token, token_to_bitmask, tokenize};
use crate::tokenset::*;
use std::io::{self, BufRead, Write};
use std::path::Path;

const CHAMP_PATH: &str = "../models/champion.bin";
const WINDOW_SIZE: usize = 8;
const DEFAULT_MAX_TOKENS: usize = 32;

fn load_champion() -> io::Result<Box<NeuralNet>> {
    if !Path::new(CHAMP_PATH).exists() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("Champion model not found at {CHAMP_PATH}"),
        ));
    }
    NeuralNet::load(CHAMP_PATH)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
}

#[inline(always)]
fn push_window(window: &mut [u64; WINDOW_SIZE], next: u64) {
    window.rotate_left(1);
    window[WINDOW_SIZE - 1] = next;
}

/// Converts a `Token` into a clean display string matching `tinyset.txt`.
/// Adjust the `Debug` cleanup if you prefer an explicit `match tok`.
#[inline]
fn format_token(tok: Token) -> String {
    let raw = format!("{tok:?}").to_lowercase();
    // Example: if your enum has `ChI` or `ch_i`, normalize it if needed:
    match raw.as_str() {
        "ch_i" => "i".to_string(),
        _ => raw,
    }
}

/// Returns true if the token is a single character (so we can decide whether
/// to collapse runs of single letters or print them cleanly).
#[inline(always)]
fn is_single_char(s: &str) -> bool {
    s.len() == 1
}

pub fn run_chat() {
    let mut net = match load_champion() {
        Ok(n) => {
            println!("[CHAT] Loaded champion from {CHAMP_PATH}");
            n
        }
        Err(e) => {
            eprintln!("[CHAT] {e}");
            return;
        }
    };

    println!("[CHAT] Type a prompt and press Enter. Type 'exit' or 'quit' to stop.\n");

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut input = String::with_capacity(256);
    let mut window = [0u64; WINDOW_SIZE];

    loop {
        print!("> ");
        if stdout.flush().is_err() {
            break;
        }

        input.clear();
        match stdin.lock().read_line(&mut input) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) => {
                eprintln!("[CHAT] Input error: {e}");
                break;
            }
        }

        let trimmed = input.trim();
        if trimmed.eq_ignore_ascii_case("exit") || trimmed.eq_ignore_ascii_case("quit") {
            break;
        }
        if trimmed.is_empty() {
            continue;
        }

        let prompt_tokens = tokenize(trimmed);
        window = [0u64; WINDOW_SIZE];
        for tok in prompt_tokens {
            push_window(&mut window, token_to_bitmask(tok));
        }

        // Autoregressive generation with clean spacing & optional line wrapping
        print!("[BOT] ");
        let mut prev_was_single = false;
        let mut last_tok_str = String::new();
        let mut repeat_count: u8 = 0;

        for step in 0..DEFAULT_MAX_TOKENS {
            let raw_out: u64 = net.full_forward(window);
            let out_tok = decode_token(raw_out);
            let tok_str = format_token(out_tok);

            // Track consecutive identical tokens to stop runaway loops
            if tok_str == last_tok_str {
                repeat_count += 1;
                if repeat_count >= 3 {
                    break;
                }
            } else {
                repeat_count = 0;
                last_tok_str = tok_str.clone();
            }

            let cur_is_single = is_single_char(&tok_str);
            if step > 0 {
                // Keep words space-separated, but tighten adjacent single chars
                // (except "i" which is a real word in your dataset)
                if cur_is_single && prev_was_single && tok_str != "i" {
                    // no extra space
                } else {
                    print!(" ");
                }
            }
            print!("{tok_str}");
            let _ = stdout.flush();

            prev_was_single = cur_is_single;
            push_window(&mut window, token_to_bitmask(out_tok));
        }
        println!("\n");
    }
}
