use std::fs::read_to_string;
use std::path::Path;

use common::tokenset::*;

pub fn corpus_to_tokens(dataset: &str) -> Vec<TokenSet> {
    let corpus = read_to_string(Path::new(dataset))
        .expect("Failed to read dataset from file!")
        .to_lowercase();

    corpus
        .split_whitespace()
        .flat_map(|word| {
            let token = TokenSet::from_word_lower(word.as_bytes());

            if token == TokenSet::Unk {
                word.as_bytes()
                    .iter()
                    .map(|&ch| TokenSet::from_word_lower(&[ch]))
                    .collect::<Vec<TokenSet>>()
            } else {
                vec![token]
            }
        })
        .collect()
}
