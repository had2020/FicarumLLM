pub mod loss;
pub mod manager;
pub mod nnet;
pub mod tokenizer;
pub mod tokenset;
pub mod worker;

use input_method::input;

use crate::{manager::run_manager, worker::run_worker};

fn main() {
    println!("Manager or Worker:");
    let in_v: String = input();
    if in_v.eq_ignore_ascii_case("worker") {
        println!("Manager ip_addr: ");
        let addr: String = input();
        run_worker(&addr, 1024);
    } else {
        run_manager("0.0.0.0:7878");
    }
}
