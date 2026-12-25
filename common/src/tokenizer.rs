use crate::tokenset::TokenSet;
use TokenSet::*;

impl TokenSet {
    pub fn from_word_lower(w: &[u8]) -> Self {
        match w {
            b"the" => The,
            b"a" => A,
            b"an" => An,
            b"and" => And,
            b"to" => To,
            b"was" => Was,
            b"were" => Were,
            b"is" => Is,
            b"are" => Are,
            b"in" => In,
            b"on" => On,
            b"at" => At,
            b"with" => With,
            b"for" => For,
            b"of" => Of,
            b"from" => From,
            b"he" => He,
            b"she" => She,
            b"it" => It,
            b"they" => They,
            b"we" => We,
            b"you" => You,
            b"i" => I,
            b"me" => Me,
            b"him" => Him,
            b"her" => Her,
            b"them" => Them,
            b"his" => His,
            b"their" => Their,
            b"my" => My,
            b"your" => Your,
            b"our" => Our,
            b"that" => That,
            b"this" => This,
            b"there" => There,
            b"here" => Here,
            b"but" => But,
            b"so" => So,
            b"because" => Because,
            b"when" => When,
            b"then" => Then,
            b"not" => Not,
            b"no" => No,
            b"yes" => Yes,
            b"one" => One,
            b"once" => Once,
            b"upon" => Upon,
            b"time" => Time,
            b"all" => All,
            b"very" => Very,
            b"too" => Too,
            b"up" => Up,
            b"down" => Down,
            b"out" => Out,
            b"back" => Back,
            b"away" => Away,
            // Verbs
            b"said" => Said,
            b"asked" => Asked,
            b"went" => Went,
            b"go" => Go,
            b"came" => Came,
            b"come" => Come,
            b"saw" => Saw,
            b"see" => See,
            b"looked" => Looked,
            b"look" => Look,
            b"played" => Played,
            b"play" => Play,
            b"ran" => Ran,
            b"run" => Run,
            b"walked" => Walked,
            b"jumped" => Jumped,
            b"found" => Found,
            b"find" => Find,
            b"wanted" => Wanted,
            b"want" => Want,
            b"liked" => Liked,
            b"like" => Like,
            b"loved" => Loved,
            b"love" => Love,
            b"had" => Had,
            b"have" => Have,
            b"did" => Did,
            b"do" => Do,
            b"made" => Made,
            b"make" => Make,
            b"got" => Got,
            b"get" => Get,
            b"gave" => Gave,
            b"give" => Give,
            b"took" => Took,
            b"take" => Take,
            b"put" => Put,
            b"sat" => Sat,
            b"stood" => Stood,
            b"fell" => Fell,
            b"felt" => Felt,
            b"knew" => Knew,
            b"know" => Know,
            b"thought" => Thought,
            b"think" => Think,
            b"helped" => Helped,
            b"help" => Help,
            b"shared" => Shared,
            b"smiled" => Smiled,
            b"laughed" => Laughed,
            b"cried" => Cried,
            b"hugged" => Hugged,
            b"ate" => Ate,
            b"eat" => Eat,
            b"drank" => Drank,
            b"slept" => Slept,
            b"opened" => Opened,
            b"closed" => Closed,
            b"tried" => Tried,
            b"started" => Started,
            b"stopped" => Stopped,
            b"could" => Could,
            b"would" => Would,
            b"can" => Can,
            // Nouns & Adjectives
            b"day" => Day,
            b"night" => Night,
            b"sun" => Sun,
            b"sky" => Sky,
            b"park" => Park,
            b"house" => House,
            b"home" => Home,
            b"room" => Room,
            b"bed" => Bed,
            b"door" => Door,
            b"tree" => Tree,
            b"water" => Water,
            b"food" => Food,
            b"box" => Box,
            b"ball" => Ball,
            b"toy" => Toy,
            b"car" => Car,
            b"book" => Book,
            b"flower" => Flower,
            b"cake" => Cake,
            b"girl" => Girl,
            b"boy" => Boy,
            b"mom" => Mom,
            b"dad" => Dad,
            b"friend" => Friend,
            b"man" => Man,
            b"woman" => Woman,
            b"baby" => Baby,
            b"dog" => Dog,
            b"cat" => Cat,
            b"bird" => Bird,
            b"bear" => Bear,
            b"rabbit" => Rabbit,
            b"duck" => Duck,
            b"fish" => Fish,
            b"lily" => Lily,
            b"tom" => Tom,
            b"ben" => Ben,
            b"anna" => Anna,
            b"sam" => Sam,
            b"little" => Little,
            b"big" => Big,
            b"small" => Small,
            b"happy" => Happy,
            b"sad" => Sad,
            b"good" => Good,
            b"bad" => Bad,
            b"nice" => Nice,
            b"fun" => Fun,
            b"new" => New,
            b"old" => Old,
            b"fast" => Fast,
            b"warm" => Warm,
            b"cold" => Cold,
            b"dark" => Dark,
            b"bright" => Bright,
            b"red" => Red,
            b"blue" => Blue,
            b"green" => Green,
            b"yellow" => Yellow,
            b"white" => White,
            b"black" => Black,
            b"scary" => Scary,
            b"sorry" => Sorry,

            b" " => Space,
            b"\n" => Newline,
            b"\t" => Tab,
            b"+" => Plus,
            b"=" => Equals,

            b"a" => CharA,
            b"b" => CharB,
            b"c" => CharC,
            b"d" => CharD,
            b"e" => CharE,
            b"f" => CharF,
            b"g" => CharG,
            b"h" => CharH,
            b"i" => CharI,
            b"j" => CharJ,
            b"k" => CharK,
            b"l" => CharL,
            b"m" => CharM,
            b"n" => CharN,
            b"o" => CharO,
            b"p" => CharP,
            b"q" => CharQ,
            b"r" => CharR,
            b"s" => CharS,
            b"t" => CharT,
            b"u" => CharU,
            b"v" => CharV,
            b"w" => CharW,
            b"x" => CharX,
            b"y" => CharY,
            b"z" => CharZ,

            b"0" => Digit0,
            b"1" => Digit1,
            b"2" => Digit2,
            b"3" => Digit3,
            b"4" => Digit4,
            b"5" => Digit5,

            b"<pad>" => Pad,
            b"<bos>" => Bos,
            b"<eos>" => Eos,
            b"<escape>" => Escape,
            b"<unk>" => Unk,

            _ => Unk,
        }
    }

    #[inline(always)]
    pub const fn from_ascii_byte(b: u8) -> Self {
        use TokenSet::*;
        match b {
            b' ' => Space,
            b'\n' => Newline,
            b'\t' => Tab,
            b'+' => Plus,
            b'-' => Dash,
            b'=' => Equals,
            b'.' => Period,
            b',' => Comma,
            b'"' => Quote,
            b'!' => Exclam,
            b'?' => Question,
            b'\'' => Apostrophe,
            b':' => Colon,
            b'a'..=b'z' => Self::from_u8(0b0010_0000 + (b - b'a')),
            b'A'..=b'Z' => Self::from_u8(0b0010_0000 + (b - b'A')),
            b'0'..=b'5' => Self::from_u8(0b0011_1010 + (b - b'0')),
            _ => Unk,
        }
    }
}

pub fn encode_tinystories(input: &[u8], out: &mut [TokenSet]) -> usize {
    let mut n = 0usize;
    let mut i = 0usize;
    let mut word_buf = [0u8; 32];

    if n < out.len() {
        out[n] = TokenSet::Bos;
        n += 1;
    }

    while i < input.len() && n < out.len() {
        let b = input[i];
        if b.is_ascii_alphabetic() {
            let start = i;
            let mut wlen = 0usize;
            while i < input.len() && input[i].is_ascii_alphabetic() {
                if wlen < word_buf.len() {
                    word_buf[wlen] = input[i] | 0b0010_0000;
                }
                wlen += 1;
                i += 1;
            }

            if wlen <= word_buf.len() {
                let tok = TokenSet::from_word_lower(&word_buf[..wlen]);
                out[n] = tok;
                n += 1;
                continue;
            }

            let mut k = start;
            while k < i && n < out.len() {
                out[n] = TokenSet::from_ascii_byte(input[k]);
                n += 1;
                k += 1;
            }
        } else {
            out[n] = TokenSet::from_ascii_byte(b);
            n += 1;
            i += 1;
        }
    }

    if n < out.len() {
        out[n] = TokenSet::Eos;
        n += 1;
    }
    n
}
