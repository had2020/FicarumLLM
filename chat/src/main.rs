use krak_net_ml::{
    fs_net_helpers::*,
    ternary_ml::{TrinarizedAttentionLayer, TrinarizedLeakySpikingLayer, TrinarizedSpikingLayer},
};

#[inline(always)]
fn byte_to_bits_u32(byte: u8) -> u32 {
    let b = byte & !0x20;
    let idx = b.wrapping_sub(b'A');
    let is_alpha = (byte < 128) & (idx < 26);
    let is_space = byte == b' ';

    let shift = if is_alpha {
        idx.wrapping_add(1)
    } else if is_space {
        27
    } else {
        0
    };

    1u32.wrapping_shl(shift as u32).wrapping_sub(1)
}

#[inline(always)]
fn bits_u32_to_byte(bits: u32) -> u8 {
    let count = bits.count_ones() as u8;
    if count == 0 {
        0
    } else if count == 27 {
        b' '
    } else {
        (b'A' - 1).wrapping_add(count)
    }
}

fn bits_to_chars(packed: u64) -> [char; 2] {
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
    l0: TrinarizedSpikingLayer<4, 256, 4>,        // 256 -> 256
    l1: TrinarizedAttentionLayer<4, 512, 8>,      // 256 -> 512
    l2: TrinarizedLeakySpikingLayer<8, 1024, 16>, // 512 -> 1024
    l3: TrinarizedSpikingLayer<16, 512, 8>,       // 1024 -> 512
    l4: TrinarizedSpikingLayer<8, 256, 4>,        // 512 -> 256
    l5: TrinarizedSpikingLayer<4, 64, 1>,         // 256 -> 64

    l1_hist: [[u64; 4]; MAX_SEQ],
    l1_pos: usize,
    l1_len: usize,
}

impl NueralNet {
    fn load<P: AsRef<std::path::Path>>(path: P) -> std::io::Result<Box<Self>> {
        load_from_file(path)
    }

    pub fn full_forward(&mut self, inputs: [u64; 4]) -> u64 {
        let mut buf0_256 = [0_u64; 4];
        let mut buf0_512 = [0_u64; 8];
        let mut buf0_1024 = [0_u64; 16];
        let mut buf0_64 = [0_u64; 1];

        //let pop = |s: &[u64]| -> u32 { s.iter().map(|w| w.count_ones()).sum() };

        // println!("in : n0={} pop={}/256", inputs[0] & 1, pop(&inputs));

        // l0: 256 -> 256
        self.l0.forward(&inputs, &mut buf0_256);
        // println!("l0 : n0={} pop={}/256", buf0_256[0] & 1, pop(&buf0_256));
        for i in 0..4 {
            buf0_256[i] ^= inputs[i];
        }
        let skip_256 = buf0_256;

        self.l1_hist[self.l1_pos] = buf0_256;
        self.l1_pos = (self.l1_pos + 1) & (MAX_SEQ - 1);
        self.l1_len = (self.l1_len + 1).min(MAX_SEQ);

        // l1: 256 -> 512
        self.l1
            .forward(&buf0_256, &self.l1_hist[..self.l1_len], &mut buf0_512);
        //println!("l1 : n0={} pop={}/512", buf0_512[0] & 1, pop(&buf0_512));
        for i in 0..8 {
            buf0_512[i] ^= skip_256[i & 3];
        }
        let skip_512 = buf0_512;

        // l2: 512 -> 1024
        self.l2.forward(&buf0_512, &mut buf0_1024);
        //println!("l2 : n0={} pop={}/1024", buf0_1024[0] & 1, pop(&buf0_1024));
        for i in 0..16 {
            buf0_1024[i] ^= skip_512[i & 7];
        }

        // l3: 1024 -> 512
        self.l3.forward(&buf0_1024, &mut buf0_512);
        //println!("l3 : n0={} pop={}/512", buf0_512[0] & 1, pop(&buf0_512));
        for i in 0..8 {
            buf0_512[i] ^= skip_512[i];
        }

        // l4: 512 -> 256
        self.l4.forward(&buf0_512, &mut buf0_256);
        //println!("l4 : n0={} pop={}/256", buf0_256[0] & 1, pop(&buf0_256));
        for i in 0..4 {
            buf0_256[i] ^= skip_256[i];
        }

        // l5: 256 -> 64
        self.l5.forward(&buf0_256, &mut buf0_64);
        //println!("l5 : n0={} pop={}/64", buf0_64[0] & 1, pop(&buf0_64));

        buf0_64[0]
    }
}

pub fn main() {
    use std::io::{self, BufRead, Write};

    let mut bot: Box<NueralNet> =
        NueralNet::load(std::path::Path::new("../champions/maleficarum.bin"))
            .expect("Failed to load saved net!");

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut writer = stdout.lock();

    let mut line = String::with_capacity(128);
    const GEN_STEPS: usize = 16;

    writeln!(writer, "\n[SYS] CHAT ready (type 'quit' to exit)").unwrap();

    loop {
        write!(writer, "> ").unwrap();
        writer.flush().unwrap();

        line.clear();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            break; // EOF
        }

        let trimmed = line.trim();
        if trimmed.eq_ignore_ascii_case("quit") {
            break;
        }

        let bytes = trimmed.as_bytes();
        let mut window = [b' '; 8];
        let copy_len = bytes.len().min(8);
        window[8 - copy_len..].copy_from_slice(&bytes[bytes.len() - copy_len..]);

        let mut inputs: [u64; 4] = input_window_to_bits(window);

        let mut out_buf = [0u8; GEN_STEPS * 2];

        for step in 0..GEN_STEPS {
            let out_bits: u64 = bot.full_forward(inputs);
            let [c0, c1] = bits_to_chars(out_bits);

            out_buf[step * 2] = c0 as u8;
            out_buf[step * 2 + 1] = c1 as u8;

            inputs = [inputs[1], inputs[2], inputs[3], out_bits];
        }

        writer.write_all(&out_buf).unwrap();
        writeln!(writer).unwrap();
    }
}
