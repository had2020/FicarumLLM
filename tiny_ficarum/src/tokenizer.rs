use crate::tokenset::Token;

/// Tokenizes input text into a sequence of tokens according to the tokenset vocabulary.
///
/// - Converts input to lowercase
/// - Skips whitespace
/// - Uses greedy matching for multi-character tokens (longest match wins)
/// - Falls back to character-level tokens for unmatched characters
pub fn tokenize(text: &str) -> Vec<Token> {
    let text = text.to_lowercase();
    let chars: Vec<char> = text.chars().collect();
    let mut tokens = Vec::new();
    let mut i = 0;

    while i < chars.len() {
        // Skip whitespace
        if chars[i] == ' ' {
            i += 1;
            continue;
        }

        // Try to match a multi-character token
        if let Some((token, len)) = match_token(&chars[i..]) {
            tokens.push(token);
            i += len;
        } else {
            // Fall back to character token
            if let Some(token) = char_to_token(chars[i]) {
                tokens.push(token);
            }
            i += 1;
        }
    }

    tokens
}

/// Attempts to match a multi-character token from the given character slice.
///
/// Returns `(token, length)` if a multi-character token is found, otherwise `None`.
fn match_token(chars: &[char]) -> Option<(Token, usize)> {
    // Check longer tokens first (greedy: longest match wins)

    // 4-character tokens
    if chars.len() >= 4 {
        let s = &chars[..4];
        if s == &['t', 'h', 'a', 't'] {
            return Some((Token::that, 4));
        }
        if s == &['t', 'h', 'i', 's'] {
            return Some((Token::this, 4));
        }
        if s == &['w', 'h', 'a', 't'] {
            return Some((Token::what, 4));
        }
        if s == &['h', 'e', 'l', 'p'] {
            return Some((Token::help, 4));
        }
        if s == &['l', 'i', 'k', 'e'] {
            return Some((Token::like, 4));
        }
        if s == &['k', 'n', 'o', 'w'] {
            return Some((Token::know, 4));
        }
        if s == &['g', 'o', 'o', 'd'] {
            return Some((Token::good, 4));
        }
    }

    // 3-character tokens
    if chars.len() >= 3 {
        let s = &chars[..3];
        if s == &['b', 'y', 'e'] {
            return Some((Token::bye, 3));
        }
        if s == &['y', 'e', 's'] {
            return Some((Token::yes, 3));
        }
        if s == &['h', 'o', 'w'] {
            return Some((Token::how, 3));
        }
        if s == &['n', 'o', 't'] {
            return Some((Token::not, 3));
        }
        if s == &['f', 'i', 'n', 'e'] {
            return Some((Token::fine, 3));
        }
        if s == &['n', 'e', 'w'] {
            return Some((Token::new, 3));
        }
        if s == &['b', 'a', 'd'] {
            return Some((Token::bad, 3));
        }
        if s == &['c', 'a', 'n'] {
            return Some((Token::can, 3));
        }
    }

    // 2-character tokens
    if chars.len() >= 2 {
        let s = &chars[..2];
        if s == &['h', 'i'] {
            return Some((Token::hi, 2));
        }
        if s == &['i', 't'] {
            return Some((Token::it, 2));
        }
        if s == &['n', 'o'] {
            return Some((Token::no, 2));
        }
        if s == &['o', 'k'] {
            return Some((Token::ok, 2));
        }
        if s == &['i', 's'] {
            return Some((Token::is, 2));
        }
        if s == &['d', 'o'] {
            return Some((Token::do_, 2));
        }
        if s == &['m', 'e'] {
            return Some((Token::me, 2));
        }
    }

    // Single-character word tokens (only 'i' is a standalone word)
    if !chars.is_empty() && chars[0] == 'i' {
        return Some((Token::i, 1));
    }

    None
}

/// Converts a character to its corresponding token (letter tokens).
///
/// Returns `Some(token)` for alphabetic characters, `None` otherwise.
fn char_to_token(c: char) -> Option<Token> {
    if c >= 'a' && c <= 'z' {
        let val = (c as u8 - 'a' as u8) + 27;
        Some(unsafe { std::mem::transmute(val) })
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tokenize_hi() {
        let result = tokenize("hi");
        assert_eq!(result, vec![Token::hi]);
    }

    #[test]
    fn test_tokenize_bye() {
        let result = tokenize("bye");
        assert_eq!(result, vec![Token::bye]);
    }

    #[test]
    fn test_tokenize_hello_world() {
        let result = tokenize("hello world");
        // "hello" is not a vocabulary token, so it tokenizes to individual letters
        assert_eq!(
            result,
            vec![
                Token::h,
                Token::e,
                Token::l,
                Token::l,
                Token::o,
                Token::w,
                Token::o,
                Token::r,
                Token::l,
                Token::d,
            ]
        );
    }

    #[test]
    fn test_tokenize_i_am() {
        let result = tokenize("i am");
        assert_eq!(result, vec![Token::i, Token::a, Token::m]);
    }

    #[test]
    fn test_tokenize_this_is_help() {
        let result = tokenize("this is help");
        assert_eq!(result, vec![Token::this, Token::is, Token::help,]);
    }

    #[test]
    fn test_tokenize_hello_i_am_here() {
        let result = tokenize("hello i am here");
        // "hello" -> individual letters, "i" -> word token, "am" -> a + m, "here" -> here
        assert_eq!(
            result,
            vec![
                Token::h,
                Token::e,
                Token::l,
                Token::l,
                Token::o,
                Token::i,
                Token::a,
                Token::m,
                Token::h,
                Token::e,
                Token::r,
                Token::e,
            ]
        );
    }

    #[test]
    fn test_tokenize_uppercase() {
        let result = tokenize("Hello World");
        // "Hello World" -> "hello world" (lowercased), both tokenize to individual letters
        assert_eq!(
            result,
            vec![
                Token::h,
                Token::e,
                Token::l,
                Token::l,
                Token::o,
                Token::w,
                Token::o,
                Token::r,
                Token::l,
                Token::d,
            ]
        );
    }

    #[test]
    fn test_tokenize_single_char() {
        let result = tokenize("abc");
        assert_eq!(result, vec![Token::a, Token::b, Token::c,]);
    }

    #[test]
    fn test_tokenize_conversational() {
        let result = tokenize("hi what is your name");
        // "your" -> individual letters (no "your" token), "name" ends with "me" token
        assert_eq!(
            result,
            vec![
                Token::hi,
                Token::what,
                Token::is,
                Token::y,
                Token::o,
                Token::u,
                Token::r,
                Token::n,
                Token::a,
                Token::me,
            ]
        );
    }
}
