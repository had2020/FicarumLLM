use std::fs::read;
use std::path::Path;

use common::tokenizer::*;
use common::tokenset::*;

pub fn corpus_to_tokens(dataset: &str) -> Vec<TokenSet> {
    let corpus =
        std::fs::read(std::path::Path::new(dataset)).expect("Failed to read dataset from file!");

    let mut tokens = Vec::with_capacity(corpus.len() / 3);
    let bytes = corpus.as_slice();
    let mut i = 0;
    let mut lower_buf = [0u8; 64];

    while i < bytes.len() {
        let b = bytes[i];

        if !b.is_ascii_alphabetic() {
            if b != b'\r' {
                tokens.push(BYTE_LUT[b as usize]);
            }
            i += 1;
            continue;
        }

        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
            i += 1;
        }

        let word = &bytes[start..i];
        if word.len() <= lower_buf.len() {
            for (dst, &src) in lower_buf.iter_mut().zip(word.iter()) {
                *dst = src | 0x20;
            }

            let lower_word = &lower_buf[..word.len()];
            let token = TokenSet::from_word_lower(lower_word);

            if token != TokenSet::Unk {
                tokens.push(token);
            } else {
                for &ch in lower_word {
                    tokens.push(BYTE_LUT[ch as usize]);
                }
            }
        } else {
            for &ch in word {
                tokens.push(BYTE_LUT[ch as usize]);
            }
        }
    }

    tokens
}
