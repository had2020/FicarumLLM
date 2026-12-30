use rand::random;

use crate::nnet::*;
use crate::tokenizer::*;
use crate::tokenset::*;

pub fn run_worker() {
    let mut net = NeuralNet::new(random());
    let out: u64 = net.full_forward([0, 3, 4, 4, 55, 55, 44, 445]);
    println!("{:?}", out);
}
