use crate::nnet::NeuralNet;
use crate::tokenizer::{decode_token, token_to_bitmask, tokenize};
use crate::tokenset::Token;
use rand::random;
use std::path::Path;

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
