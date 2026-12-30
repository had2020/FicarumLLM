use rand::random;

use crate::embedding::*;
use crate::nnet::*;
use crate::tokenizer::*;
use crate::tokenset::*;

pub fn run_worker() {
    loop {
        let mut net = NeuralNet::new(random());
        let out: u64 = net.full_forward([0, 3, 4, 4, 55, 55, 44, 445]);
        let output = bitmask_to_token(out);
        if output.is_some() {
            println!("{:?}", output);
        }
    }
}
