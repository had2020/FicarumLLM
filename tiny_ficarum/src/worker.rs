use std::path::Path;
use std::process::exit;

use rand::random;

use crate::nnet::*;
use crate::tokenizer::*;
use crate::tokenset::*;

pub fn run_worker() {
    let dataset: String = std::fs::read_to_string(Path::new("../datasets/tinyset.txt"))
        .expect("Failed to read dataset file!");
    //for i in dataset

    let mut prng: u64 = random();
    let mut net = NeuralNet::new(prng);
    loop {
        prng = net.mutate(prng, 16);
        let out: u64 = net.full_forward([0, 3, 4, 4, 55, 55, 44, 445]);
        let output: Token = decode_token(out);
        println!("{:?}", output);
        if output == Token::bad {
            break;
        }
    }
}
