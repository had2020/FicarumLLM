use std::path::Path;

use rand::random;

use crate::embedding::*;
use crate::nnet::*;
use crate::tokenizer::*;
use crate::tokenset::*;

pub fn run_worker() {
    let dataset: String = std::fs::read_to_string(Path::new("../datasets/tinyset.txt"))
        .expect("Failed to read dataset file!");
    //for i in dataset

    let mut net = NeuralNet::new(random());
    let out: u64 = net.full_forward([0, 3, 4, 4, 55, 55, 44, 445]);
    let output = decode_nearest_token(out);
    println!("{:?}", output);
}
