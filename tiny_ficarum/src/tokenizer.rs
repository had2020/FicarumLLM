use crate::tokenset::Token;

const LETTER_TOKENS: [Token; 26] = [
    Token::a,
    Token::b,
    Token::c,
    Token::d,
    Token::e,
    Token::f,
    Token::g,
    Token::h,
    Token::ch_i,
    Token::j,
    Token::k,
    Token::l,
    Token::m,
    Token::n,
    Token::o,
    Token::p,
    Token::q,
    Token::r,
    Token::s,
    Token::t,
    Token::u,
    Token::v,
    Token::w,
    Token::x,
    Token::y,
    Token::z,
];

pub fn tokenize(text: &str) -> Vec<Token> {
    let text = text.to_ascii_lowercase();
    let bytes = text.as_bytes();
    let mut tokens = Vec::with_capacity(bytes.len());
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] == b' ' {
            i += 1;
            continue;
        }

        if let Some((token, len)) = match_token(&bytes[i..]) {
            tokens.push(token);
            i += len;
        } else {
            if let Some(token) = byte_to_token(bytes[i]) {
                tokens.push(token);
            }
            i += 1;
        }
    }

    tokens
}

#[inline(always)]
fn match_token(bytes: &[u8]) -> Option<(Token, usize)> {
    if bytes.len() >= 4 {
        match &bytes[..4] {
            b"that" => return Some((Token::that, 4)),
            b"this" => return Some((Token::this, 4)),
            b"what" => return Some((Token::what, 4)),
            b"help" => return Some((Token::help, 4)),
            b"like" => return Some((Token::like, 4)),
            b"know" => return Some((Token::know, 4)),
            b"good" => return Some((Token::good, 4)),
            b"fine" => return Some((Token::fine, 4)), // Fixed: was 3
            _ => {}
        }
    }

    if bytes.len() >= 3 {
        match &bytes[..3] {
            b"bye" => return Some((Token::bye, 3)),
            b"yes" => return Some((Token::yes, 3)),
            b"how" => return Some((Token::how, 3)),
            b"not" => return Some((Token::not, 3)),
            b"new" => return Some((Token::new, 3)),
            b"bad" => return Some((Token::bad, 3)),
            b"can" => return Some((Token::can, 3)),
            b"you" => return Some((Token::you, 3)),
            b"are" => return Some((Token::are, 3)),
            _ => {}
        }
    }

    if bytes.len() >= 2 {
        match &bytes[..2] {
            b"hi" => return Some((Token::hi, 2)),
            b"it" => return Some((Token::it, 2)),
            b"no" => return Some((Token::no, 2)),
            b"ok" => return Some((Token::ok, 2)),
            b"is" => return Some((Token::is, 2)),
            b"do" => return Some((Token::do_, 2)),
            b"me" => return Some((Token::me, 2)),
            _ => {}
        }
    }

    if !bytes.is_empty() && bytes[0] == b'i' {
        return Some((Token::i, 1));
    }

    None
}

#[inline(always)]
fn byte_to_token(b: u8) -> Option<Token> {
    let idx = b.wrapping_sub(b'a') as usize;
    if idx < 26 {
        Some(LETTER_TOKENS[idx])
    } else {
        None
    }
}

#[inline(always)]
pub fn token_to_bitmask(token: Token) -> u64 {
    token as u64
}

#[inline(always)]
pub fn decode_token(raw: u64) -> Token {
    let ones = raw.count_ones();
    let k = ones.clamp(1, 53);
    let mask = (1u64 << k) - 1;
    unsafe { core::mem::transmute::<u64, Token>(mask) }
}
