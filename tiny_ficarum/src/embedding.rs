use crate::tokenset::{Token, VOCAB_SIZE};

#[inline(always)]
pub fn token_to_bitmask(token: Token) -> u64 {
    1u64 << (token as u8)
}

pub fn bitmask_to_token(mask: u64) -> Token {
    let idx = mask.trailing_zeros();
    if mask.is_power_of_two() && idx <= 52 {
        unsafe { core::mem::transmute::<u8, Token>(idx as u8) }
    } else {
        Token::EOS
    }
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
