use std::path::Path;

use input_method::input;
use krak_net_ml::{
    fs_net_helpers::*,
    ternary_ml::{TrinarizedAttentionLayer, TrinarizedLeakySpikingLayer, TrinarizedSpikingLayer},
};

const NUM_SYMS: usize = 29;

const fn make_embeddings() -> [u32; NUM_SYMS] {
    let mut table = [0u32; NUM_SYMS];
    let mut state: u64 = 1234567890123456789;
    let mut sym = 0;

    while sym < NUM_SYMS {
        let mut bits: u32 = 0b0000_0000_0000_0000_1111_1111_1111_1111;
        let mut i: u32 = 31;
        while i > 0 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let j = ((state >> 32) as u32) % (i + 1);

            let bi = (bits >> i) & 1;
            let bj = (bits >> j) & 1;
            let diff = bi ^ bj;
            bits ^= (diff << i) | (diff << j);

            i -= 1;
        }
        table[sym] = bits;
        sym += 1;
    }

    table
}

const CHAR_EMBEDDINGS: [u32; NUM_SYMS] = make_embeddings();

#[inline(always)]
fn byte_to_bits_u32(byte: u8) -> u32 {
    let b = byte & !0b0010_0000;
    let idx = b.wrapping_sub(b'A');
    let sym = if (byte < 128) & (idx < 26) {
        idx as usize
    } else if byte == b' ' {
        26
    } else if byte == b'.' {
        27
    } else {
        28
    };
    CHAR_EMBEDDINGS[sym]
}

#[inline(always)]
fn bits_u32_to_byte(bits: u32) -> u8 {
    let mut best_sym = 28usize;
    let mut best_dist = u32::MAX;
    let mut sym = 0;

    while sym < NUM_SYMS {
        let d = (bits ^ CHAR_EMBEDDINGS[sym]).count_ones();
        if d < best_dist {
            best_dist = d;
            best_sym = sym;
        }
        sym += 1;
    }

    if best_sym < 26 {
        b'A' + best_sym as u8
    } else if best_sym == 26 {
        b' '
    } else if best_sym == 27 {
        b'.'
    } else {
        b'?'
    }
}

pub fn bits_to_chars(packed: u64) -> [char; 2] {
    let c0 = bits_u32_to_byte(packed as u32) as char;
    let c1 = bits_u32_to_byte((packed >> 32) as u32) as char;
    [c0, c1]
}

pub fn bits_to_bytes(packed: u64) -> [u8; 2] {
    [
        bits_u32_to_byte(packed as u32),
        bits_u32_to_byte((packed >> 32) as u32),
    ]
}

pub fn input_window_to_bits(ch_buf: [u8; 8]) -> [u64; 4] {
    let c0 = byte_to_bits_u32(ch_buf[0]) as u64;
    let c1 = byte_to_bits_u32(ch_buf[1]) as u64;
    let c2 = byte_to_bits_u32(ch_buf[2]) as u64;
    let c3 = byte_to_bits_u32(ch_buf[3]) as u64;
    let c4 = byte_to_bits_u32(ch_buf[4]) as u64;
    let c5 = byte_to_bits_u32(ch_buf[5]) as u64;
    let c6 = byte_to_bits_u32(ch_buf[6]) as u64;
    let c7 = byte_to_bits_u32(ch_buf[7]) as u64;

    [
        c0 | (c1 << 32),
        c2 | (c3 << 32),
        c4 | (c5 << 32),
        c6 | (c7 << 32),
    ]
}

const MAX_SEQ: usize = 64;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct NueralNet {
    l0: TrinarizedSpikingLayer<4, 256, 4>,
    l1: TrinarizedAttentionLayer<4, 512, 8>,
    l2: TrinarizedLeakySpikingLayer<8, 1024, 16>,
    l3: TrinarizedSpikingLayer<16, 512, 8>,
    l4: TrinarizedSpikingLayer<8, 256, 4>,
    l5: TrinarizedSpikingLayer<4, 64, 1>,

    l1_hist: [[u64; 4]; MAX_SEQ],
    l1_pos: usize,
    l1_len: usize,
}

impl NueralNet {
    fn load<P: AsRef<Path>>(path: P) -> std::io::Result<Box<Self>> {
        load_from_file(path)
    }

    #[inline(always)]
    pub fn reset_history(&mut self) {
        self.l1_pos = 0;
        self.l1_len = 0;
    }

    pub fn full_forward(&mut self, inputs: [u64; 4]) -> u64 {
        let mut buf0_256 = [0_u64; 4];
        let mut buf0_512 = [0_u64; 8];
        let mut buf0_1024 = [0_u64; 16];
        let mut buf0_64 = [0_u64; 1];

        self.l0.forward(&inputs, &mut buf0_256);
        for i in 0..4 {
            buf0_256[i] ^= inputs[i];
        }
        let skip_256 = buf0_256;

        self.l1_hist[self.l1_pos] = buf0_256;
        self.l1_pos = (self.l1_pos + 1) & (MAX_SEQ - 1);
        self.l1_len = (self.l1_len + 1).min(MAX_SEQ);

        self.l1
            .forward(&buf0_256, &self.l1_hist[..self.l1_len], &mut buf0_512);
        for i in 0..8 {
            buf0_512[i] ^= skip_256[i & 3];
        }
        let skip_512 = buf0_512;

        self.l2.forward(&buf0_512, &mut buf0_1024);
        for i in 0..16 {
            buf0_1024[i] ^= skip_512[i & 7];
        }

        self.l3.forward(&buf0_1024, &mut buf0_512);
        for i in 0..8 {
            buf0_512[i] ^= skip_512[i];
        }

        self.l4.forward(&buf0_512, &mut buf0_256);
        for i in 0..4 {
            buf0_256[i] ^= skip_256[i];
        }

        self.l5.forward(&buf0_256, &mut buf0_64);

        buf0_64[0]
    }
}

fn debug_eval_dataset(net: &mut NueralNet, path: &Path) {
    let Ok(dataset) = std::fs::read(path) else {
        eprintln!("[DEBUG] Could not read {}", path.display());
        return;
    };
    if dataset.len() < 16 {
        return;
    }

    net.reset_history();
    let end = dataset.len() - 8;

    println!(
        "[DEBUG] Evaluating {} ({} bytes)",
        path.display(),
        dataset.len()
    );
    println!("WIN | INPUT      | EXP  | GOT  | ERR (c0/c1)");
    println!("----+------------+------+------+----------------");

    let mut inputs: [u64; 4] = input_window_to_bits([
        dataset[0], dataset[1], dataset[2], dataset[3], dataset[4], dataset[5], dataset[6],
        dataset[7],
    ]);

    let mut total_err: u32 = 0;
    let mut exact_wins: u32 = 0;
    let mut win_idx: usize = 0;
    let mut i = 8;

    while i <= end {
        let in_str = std::str::from_utf8(&dataset[i - 8..i]).unwrap_or("????????");
        let exp_str = std::str::from_utf8(&dataset[i..i + 2]).unwrap_or("??");

        let w = &dataset[i..i + 8];
        let expected: [u64; 4] =
            input_window_to_bits([w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]]);
        let out: u64 = net.full_forward(inputs);

        let e0 = ((out as u32) ^ (expected[0] as u32)).count_ones();
        let e1 = (((out >> 32) as u32) ^ ((expected[0] >> 32) as u32)).count_ones();
        let err = e0 + e1;
        total_err += err;

        let [g0, g1] = bits_to_chars(out);
        let status = if err == 0 {
            exact_wins += 1;
            "EXACT"
        } else {
            "MISS"
        };

        println!(
            "{:>3} | '{:<8}' | '{:<2}' | '{}{}' | {:>2} ({:>2}/{:>2}) {}",
            win_idx, in_str, exp_str, g0, g1, err, e0, e1, status
        );

        inputs = expected;
        i += 8;
        win_idx += 1;
    }

    println!(
        "[DEBUG] Total err: {} | Exact windows: {}/{} | Avg err/win: {:.2}\n",
        total_err,
        exact_wins,
        win_idx,
        total_err as f64 / win_idx.max(1) as f64
    );

    net.reset_history();
}

pub fn main() {
    let champion_path = Path::new("../champions/maleficarum.bin");
    let mut net = *NueralNet::load(champion_path).expect("Failed to load champion!");

    debug_eval_dataset(&mut net, Path::new("../datasets/shiplog.txt"));

    loop {
        println!("Prompt (8+ chars, or 'quit'): ");
        let line = input();
        let trimmed = line.trim();
        if trimmed.eq_ignore_ascii_case("quit") {
            break;
        }

        net.reset_history();
        let mut window = [b' '; 8];
        let bytes = trimmed.as_bytes();
        let start = bytes.len().saturating_sub(8);
        let slice = &bytes[start..];
        let offset = 8 - slice.len();
        window[offset..].copy_from_slice(slice);

        print!("Output: ");
        for _ in 0..32 {
            let inputs = input_window_to_bits(window);
            let out = net.full_forward(inputs);
            let [b0, b1] = bits_to_bytes(out);
            print!("{}{}", b0 as char, b1 as char);

            window.copy_within(2..8, 0);
            window[6] = b0;
            window[7] = b1;
        }
        println!("\n");
    }
}
