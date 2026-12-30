use crate::tokenset::{Token, VOCAB_SIZE};

#[inline(always)]
pub fn token_to_bitmask(token: Token) -> u64 {
    1u64 << (token as u8)
}

pub fn token_id(token: Token) -> usize {
    token as usize
}

pub fn hamming_distance(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

pub fn similarity(token_a: Token, token_b: Token) -> f64 {
    let a = token_to_bitmask(token_a);
    let b = token_to_bitmask(token_b);

    if a == b {
        return 1.0;
    }

    let distance = hamming_distance(a, b);
    let max_distance = (VOCAB_SIZE - 1) as u32;
    1.0 - (distance as f64 / max_distance as f64)
}

#[inline(always)]
pub fn decode_nearest_token(raw: u64) -> Token {
    let valid = raw & ((1u64 << VOCAB_SIZE) - 1);
    if valid == 0 {
        return Token::EOS;
    }
    let idx = valid.trailing_zeros() as u8;
    unsafe { core::mem::transmute::<u8, Token>(idx) }
}
