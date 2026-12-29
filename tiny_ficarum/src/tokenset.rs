#[allow(non_camel_case_types)]
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Token {
    // Control (2)
    BOS = 0,
    EOS = 1,

    // Core Conversational Words (25)
    hi = 2,
    bye = 3,
    yes = 4,
    no = 5,
    ok = 6,
    i = 7,
    you = 8,
    it = 9,
    what = 10,
    how = 11,
    is = 12,
    are = 13,
    do_ = 14,
    like = 15,
    know = 16,
    help = 17,
    can = 18,
    not = 19,
    good = 20,
    bad = 21,
    fine = 22,
    new = 23,
    this = 24,
    that = 25,
    me = 26,

    // Basic English Letters a-z (26)
    a = 27,
    b = 28,
    c = 29,
    d = 30,
    e = 31,
    f = 32,
    g = 33,
    h = 34,
    ch_i = 35,
    j = 36,
    k = 37,
    l = 38,
    m = 39,
    n = 40,
    o = 41,
    p = 42,
    q = 43,
    r = 44,
    s = 45,
    t = 46,
    u = 47,
    v = 48,
    w = 49,
    x = 50,
    y = 51,
    z = 52,
}

pub const VOCAB_SIZE: usize = 53;

pub const VOCAB: [&str; VOCAB_SIZE] = [
    "<BOS>", "<EOS>", "hi", "bye", "yes", "no", "ok", "i", "you", "it", "what", "how", "is", "are",
    "do", "like", "know", "help", "can", "not", "good", "bad", "fine", "new", "this", "that", "me",
    "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s",
    "t", "u", "v", "w", "x", "y", "z",
];
