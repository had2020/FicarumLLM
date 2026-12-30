pub mod chat;
pub mod eval_debug;
pub mod loss;
pub mod manager;
pub mod nnet;
pub mod tokenizer;
pub mod tokenset;
pub mod worker;

use input_method::input;

use crate::{chat::run_chat, eval_debug::run_expecteds, manager::run_manager, worker::run_worker};

fn main() {
    println!("Manager, Worker, Eval, or Chat:");
    let in_v: String = input();
    if in_v.eq_ignore_ascii_case("worker") {
        println!("Manager ip_addr: ");
        let addr: String = input();
        run_worker(&addr, 1024);
    } else if in_v.eq_ignore_ascii_case("manager") {
        run_manager("0.0.0.0:7878");
    } else if in_v.eq_ignore_ascii_case("eval") {
        run_expecteds();
    } else {
        run_chat();
    }
}
