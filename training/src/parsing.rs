use std::fs::read_to_string;
use std::path::Path;

use common::tokenset::*;

pub fn corpus_to_tokens(dataset: &str) -> Vec<TokenSet> {
    let corpus = read_to_string(Path::new(dataset))
        .expect("Failed to read dataset from file!")
        .to_lowercase();

    corpus
        .split_whitespace()
        .map(|word| TokenSet::from_word_lower(word.as_bytes()))
        .collect()
}
