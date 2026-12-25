use common::*;
mod parsing;
use parsing::*;

fn main() {
    println!("Tokenizing dataset...");
    let corpus = corpus_to_tokens("../datasets/tinystories-train-small-mit.txt");
    //println!("{:?}", corpus);
}
