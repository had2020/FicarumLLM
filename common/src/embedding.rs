use crate::tokenset::TokenSet;

#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Embed {
    pub control: u8,   // <PAD>, <BOS>, <EOS>, space, newline, tab, escape
    pub letter: u8,    // a-z fallback: vowel/consonant + thermometer alphabet pos
    pub grammar: u8,   // punctuation, pronouns, articles, conjunctions
    pub freq_tier: u8, // thermometer code: frequency in TinyStories (0b0000_0001..=0b1111_1111)
    pub digit_sym: u8, // 0-5, +, -, =, math/symbols
    pub pos_role: u8,  // part-of-speech bitmask (verb, past/present, noun, adj, name)
    pub semantic: u8,  // coarse meaning (living/animate, place, emotion, color, size)
    pub id_hash: u8,   // unique 8-bit fingerprint so no two tokens collide in bit-space
}

impl Embed {
    #[inline(always)]
    pub const fn to_u64(self) -> u64 {
        unsafe { core::mem::transmute(self) }
    }
}

#[repr(C, align(64))]
pub struct EmbedTable(pub [Embed; 256]);

pub static EMBED_TABLE: EmbedTable = EmbedTable(build_embed_table());

#[inline(always)]
pub const fn embed_of(tok: TokenSet) -> u64 {
    EMBED_TABLE.0[tok as usize].to_u64()
}

const fn thermo8(level: u8) -> u8 {
    if level >= 8 {
        0b1111_1111
    } else {
        (1u8 << level) - 1
    }
}

const fn mix8(x: u8) -> u8 {
    let mut v = x.wrapping_mul(0b1010_1101).wrapping_add(0b0101_0011);
    v ^= v >> 4;
    v = v.wrapping_mul(0b0110_0101);
    v ^ (v >> 3)
}

const fn build_embed_table() -> [Embed; 256] {
    let mut table = [Embed {
        control: 0,
        letter: 0,
        grammar: 0,
        freq_tier: 0,
        digit_sym: 0,
        pos_role: 0,
        semantic: 0,
        id_hash: 0,
    }; 256];

    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        let class = b >> 6; // 0b00, 0b01, 0b10, 0b11

        let mut e = Embed {
            control: 0,
            letter: 0,
            grammar: 0,
            freq_tier: thermo8(4),
            digit_sym: 0,
            pos_role: 0,
            semantic: 0,
            id_hash: mix8(b),
        };

        match class {
            // 0b00xx_xxxx: Control, Symbols & Raw ASCII Fallback
            0b00 => {
                if b <= 0b0001_1111 {
                    e.control = 0b1000_0000 | (b & 0b0001_1111);
                    e.freq_tier = if b == 0b0000_0011 {
                        thermo8(8)
                    } else {
                        thermo8(5)
                    }; // Space is max freq
                    if b >= 0b0000_0110 && b <= 0b0000_1011 {
                        e.digit_sym = 0b1000_0000 | (b - 0b0000_0110);
                    }
                } else if b <= 0b0011_1001 {
                    // CharA..=CharZ (0b0010_0000..=0b0011_1001)
                    let idx = b - 0b0010_0000;
                    let is_vowel = matches!(idx, 0 | 4 | 8 | 14 | 20) as u8;
                    e.letter = (is_vowel << 7) | thermo8((idx >> 2) + 1);
                    e.freq_tier = if is_vowel != 0 {
                        thermo8(7)
                    } else {
                        thermo8(5)
                    };
                } else {
                    // Digit0..=Digit5 (0b0011_1010..=0b0011_1111)
                    let d = b - 0b0011_1010;
                    e.digit_sym = 0b0100_0000 | thermo8(d + 1);
                    e.freq_tier = thermo8(3);
                }
            }

            // 0b01xx_xxxx: Punctuation, Articles, Pronouns & Grammar
            0b01 => {
                e.freq_tier = thermo8(7);
                if b <= 0b0100_0111 {
                    // Punctuation: Period, Comma, Quote, Exclam, Question, Apostrophe, Dash, Colon
                    let is_end = matches!(b, 0b0100_0000 | 0b0100_0011 | 0b0100_0100) as u8;
                    e.grammar = 0b1000_0000 | (is_end << 6) | (b & 0b0000_0111);
                } else if b <= 0b0101_0111 {
                    // Articles, auxiliary verbs, prepositions
                    e.grammar = 0b0100_0000 | thermo8(6);
                    e.freq_tier = thermo8(8);
                } else if b <= 0b0110_0111 {
                    // Pronouns (He, She, It, They, I, My...)
                    e.grammar = 0b0010_0000 | thermo8(5);
                    e.pos_role = 0b0000_0100; // noun-like subject/object
                } else {
                    // Conjunctions, adverbs, story markers (Once, Upon, Time, But, So...)
                    e.grammar = 0b0001_0000 | thermo8(4);
                }
            }

            // 0b10xx_xxxx: High-Frequency TinyStories Verbs
            0b10 => {
                // Most verbs in your list alternate Past (even) / Present (odd)
                let is_past = ((b & 0b0000_0001) == 0) as u8;
                e.pos_role = 0b1000_0000 | (is_past << 6);
                e.freq_tier = if b < 0b1001_0000 {
                    thermo8(7)
                } else {
                    thermo8(5)
                };
                // Coarse semantic grouping
                e.semantic = if b <= 0b1000_0001 {
                    0b0000_0001 // speech (Said, Asked)
                } else if b <= 0b1000_1111 {
                    0b0000_0010 // motion/vision (Went, Ran, Saw)
                } else if b >= 0b1011_0000 && b <= 0b1011_0011 {
                    0b0000_0100 // emotion (Smiled, Laughed, Cried, Hugged)
                } else {
                    0b0000_1000 // general action
                };
            }

            // 0b11xx_xxxx: Nouns & Adjectives
            _ => {
                if b <= 0b1110_0111 {
                    // Nouns (Day..=Sam)
                    e.pos_role = 0b0100_0000;
                    e.freq_tier = thermo8(6);
                    e.semantic = if b <= 0b1100_1001 {
                        0b0001_0000 // time/place (Day, Park, House)
                    } else if b <= 0b1101_0011 {
                        0b0010_0000 // objects (Tree, Ball, Toy, Book)
                    } else if b <= 0b1101_1011 {
                        0b0100_0000 // people (Girl, Boy, Mom, Dad)
                    } else if b <= 0b1110_0010 {
                        0b0100_0001 // animals (Dog, Cat, Bird, Bear)
                    } else {
                        0b0100_0010 // proper names (Lily, Tom, Ben, Anna, Sam)
                    };
                } else {
                    // Adjectives (Little..=Sorry)
                    e.pos_role = 0b0010_0000;
                    e.freq_tier = thermo8(5);
                    e.semantic = if b >= 0b1111_1000 && b <= 0b1111_1101 {
                        0b1000_0000 // colors (Red..=Black)
                    } else {
                        0b1000_0001 // size/emotion/state
                    };
                }
            }
        }

        table[i] = e;
        i += 1;
    }

    table
}
