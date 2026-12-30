use crate::tokenset::{Token, VOCAB_SIZE};

/// Binary embedding for tokens using Hamming distance similarity.
///
/// Each token is encoded as a binary representation of its numeric ID.
/// With VOCAB_SIZE = 53, we need ceil(log2(53)) = 6 bits per token.
/// Similarity is computed via Hamming distance: lower distance = higher similarity.
/// The encoding supports up to 63 tokens (using u64 bitmask).
/// Returns the binary bitmask representation of a token's ID.
/// Each token is mapped to a unique power-of-two bitmask for Hamming searches.
pub fn token_to_bitmask(token: Token) -> u64 {
    // Convert Token enum variant to its numeric ID and return as bitmask
    match token {
        Token::BOS => 1u64 << 0,
        Token::EOS => 1u64 << 1,
        Token::hi => 1u64 << 2,
        Token::bye => 1u64 << 3,
        Token::yes => 1u64 << 4,
        Token::no => 1u64 << 5,
        Token::ok => 1u64 << 6,
        Token::i => 1u64 << 7,
        Token::you => 1u64 << 8,
        Token::it => 1u64 << 9,
        Token::what => 1u64 << 10,
        Token::how => 1u64 << 11,
        Token::is => 1u64 << 12,
        Token::are => 1u64 << 13,
        Token::do_ => 1u64 << 14,
        Token::like => 1u64 << 15,
        Token::know => 1u64 << 16,
        Token::help => 1u64 << 17,
        Token::can => 1u64 << 18,
        Token::not => 1u64 << 19,
        Token::good => 1u64 << 20,
        Token::bad => 1u64 << 21,
        Token::fine => 1u64 << 22,
        Token::new => 1u64 << 23,
        Token::this => 1u64 << 24,
        Token::that => 1u64 << 25,
        Token::me => 1u64 << 26,
        Token::a => 1u64 << 27,
        Token::b => 1u64 << 28,
        Token::c => 1u64 << 29,
        Token::d => 1u64 << 30,
        Token::e => 1u64 << 31,
        Token::f => 1u64 << 32,
        Token::g => 1u64 << 33,
        Token::h => 1u64 << 34,
        Token::ch_i => 1u64 << 35,
        Token::j => 1u64 << 36,
        Token::k => 1u64 << 37,
        Token::l => 1u64 << 38,
        Token::m => 1u64 << 39,
        Token::n => 1u64 << 40,
        Token::o => 1u64 << 41,
        Token::p => 1u64 << 42,
        Token::q => 1u64 << 43,
        Token::r => 1u64 << 44,
        Token::s => 1u64 << 45,
        Token::t => 1u64 << 46,
        Token::u => 1u64 << 47,
        Token::v => 1u64 << 48,
        Token::w => 1u64 << 49,
        Token::x => 1u64 << 50,
        Token::y => 1u64 << 51,
        Token::z => 1u64 << 52,
    }
}

/// Returns the numeric ID of a token (0 to VOCAB_SIZE-1).
pub fn token_id(token: Token) -> usize {
    token as usize
}

/// Computes the Hamming distance between two token bitmask representations.
/// The Hamming distance is the number of bit positions where the two values differ.
/// ```
/// use tiny_ficarum::tokenset::{Token, VOCAB};
/// use tiny_ficarum::embedding::{token_to_bitmask, hamming_distance};
///
/// let dist = hamming_distance(token_to_bitmask(Token::hi), token_to_bitmask(Token::bye));
/// assert_eq!(dist, 62); // Distance between 2^2 and 2^3
/// ```
pub fn hamming_distance(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Returns the similarity score between two tokens based on Hamming distance.
/// Score = 1 - (distance / max_possible_distance), ranging from 0 (completely dissimilar) to 1 (identical).
/// For bitmask representations where each token is a unique bit, identical tokens have distance 0.
/// Similarity score in range [0, 1], where 1 means identical tokens.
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
pub fn bitmask_to_token(mask: u64) -> Option<Token> {
    let idx = mask.trailing_zeros();
    if mask.is_power_of_two() && idx <= 52 {
        Some(unsafe { core::mem::transmute::<u8, Token>(idx as u8) })
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenset::Token;

    #[test]
    fn test_token_to_bitmask_uniqueness() {
        let mut seen = std::collections::HashSet::new();
        for token_id_num in 0..VOCAB_SIZE {
            let token = unsafe { std::mem::transmute::<u8, Token>(token_id_num as u8) };
            let mask = token_to_bitmask(token);
            assert!(
                !seen.contains(&mask),
                "Duplicate bitmask for token {}",
                token_id_num
            );
            seen.insert(mask);
        }
    }

    #[test]
    fn test_hamming_distance() {
        assert_eq!(hamming_distance(1, 1), 0);
        assert_eq!(hamming_distance(1u64, 3u64), 1);
        assert_eq!(hamming_distance(1u64, 4u64), 2);
    }

    #[test]
    fn test_similarity_identical() {
        assert_eq!(similarity(Token::hi, Token::hi), 1.0);
    }

    #[test]
    fn test_similarity_different() {
        let sim = similarity(Token::hi, Token::bye);
        assert!(sim < 1.0);
    }

    #[test]
    fn test_token_id_matches_enum() {
        assert_eq!(token_id(Token::BOS), 0);
        assert_eq!(token_id(Token::EOS), 1);
        assert_eq!(token_id(Token::hi), 2);
        assert_eq!(token_id(Token::z), 52);
    }
}
