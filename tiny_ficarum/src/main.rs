pub mod embedding;
pub mod manager;
pub mod nnet;
pub mod tokenizer;
pub mod tokenset;
pub mod worker;

use input_method::input;

use crate::worker::run_worker;

fn main() {
    /*
    println!("Manager or Worker:");
    let input: String = input();
    if input.eq_ignore_ascii_case("worker") {
        run_worker();
    } else {
        // TODO...
    }*/
    run_worker();
}
