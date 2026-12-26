use common::*;
mod parsing;
use rand;
use std::alloc::{alloc, alloc_zeroed, handle_alloc_error, Layout};
use std::ptr::addr_of_mut;
use krak_net_ml::fs_net_helpers::{load_from_file, recv_over_tcp, save_to_file, send_over_tcp};
use krak_net_ml::prng_helpers::splitmix64;
use krak_net_ml::ternary_ml::{
    TrinarizedAttentionLayer, TrinarizedLeakySpikingLayer, TrinarizedScratchpadLayer,
    TrinarizedSpikingLayer,
};
use parsing::*;

pub const CTX_LEN: usize = 256;
pub const D_CHUNKS: usize = 8;
pub const FFN_CHUNKS: usize = 32;
pub const VOCAB_CHUNKS: usize = 4;  // 256 tokens

#[repr(C, align(64))]
pub struct Workspace {
    pub seq_a: [[u64; D_CHUNKS]; CTX_LEN],
    pub seq_b: [[u64; D_CHUNKS]; CTX_LEN],

    pub attn_in: [[(u64, u64); D_CHUNKS]; CTX_LEN],
    pub attn_out: [[(u64, u64); D_CHUNKS]; CTX_LEN],

    pub ffn_buf: [u64; FFN_CHUNKS],

    pub scratch_entities_a: [u64; D_CHUNKS],
    pub scratch_entities_b: [u64; D_CHUNKS],
    pub scratch_plot_a: [u64; D_CHUNKS],
    pub scratch_plot_b: [u64; D_CHUNKS],
}

impl Workspace {
    /*
    pub fn new() -> Box<Self> {
        Box::new(Self {
            seq_a: [[0; D_CHUNKS]; CTX_LEN],
            seq_b: [[0; D_CHUNKS]; CTX_LEN],
            attn_in: [[(0, 0); D_CHUNKS]; CTX_LEN],
            attn_out: [[(0, 0); D_CHUNKS]; CTX_LEN],
            ffn_buf: [0; FFN_CHUNKS],
            scratch_entities_a: [0; D_CHUNKS],
            scratch_entities_b: [0; D_CHUNKS],
            scratch_plot_a: [0; D_CHUNKS],
            scratch_plot_b: [0; D_CHUNKS],
        })
    }
    */

    pub fn new() -> Box<Self> {
        let layout = Layout::new::<Self>();
        let ptr = unsafe { alloc_zeroed(layout) as *mut Self };
        if ptr.is_null() {
            handle_alloc_error(layout);
        }
        unsafe { Box::from_raw(ptr) }
    }

    #[inline(always)]
    pub fn reset_scratchpads(&mut self) {
        self.scratch_entities_a = [0; D_CHUNKS];
        self.scratch_entities_b = [0; D_CHUNKS];
        self.scratch_plot_a = [0; D_CHUNKS];
        self.scratch_plot_b = [0; D_CHUNKS];
    }
}

#[inline(always)]
fn pack_attn(src: &[[u64; D_CHUNKS]], dst: &mut [[(u64, u64); D_CHUNKS]]) {
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        for i in 0..D_CHUNKS {
            d[i] = (s[i], 0);
        }
    }
}

#[inline(always)]
fn unpack_attn(src: &[[(u64, u64); D_CHUNKS]], dst: &mut [[u64; D_CHUNKS]]) {
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        for i in 0..D_CHUNKS {
            d[i] = s[i].0;
        }
    }
}

#[inline(always)]
fn run_attn_bucket<const N: usize>(
    layer: &TrinarizedAttentionLayer<8, 512, 8>,
    ws: &mut Workspace,
    seq_len: usize,
) {
    const { assert!(N <= CTX_LEN) };
    if seq_len < N {
        ws.attn_in[seq_len..N].fill([(0, 0); D_CHUNKS]);
    }
    let (inp, out) = unsafe {
        (
            &*(ws.attn_in.as_ptr() as *const [[(u64, u64); D_CHUNKS]; N]),
            &mut *(ws.attn_out.as_mut_ptr() as *mut [[(u64, u64); D_CHUNKS]; N]),
        )
    };
    layer.forward(inp, out);
}

#[inline(always)]
fn dispatch_attn(
    layer: &TrinarizedAttentionLayer<8, 512, 8>,
    ws: &mut Workspace,
    seq_len: usize,
) {
    match seq_len {
        1..=32 => run_attn_bucket::<32>(layer, ws, seq_len),
        33..=64 => run_attn_bucket::<64>(layer, ws, seq_len),
        65..=128 => run_attn_bucket::<128>(layer, ws, seq_len),
        _ => run_attn_bucket::<CTX_LEN>(layer, ws, seq_len),
    }
}

#[repr(C, align(64))]
pub struct NueralNet {
    // STAGE 0: Input Projection & Local N-Gram Decay
    // in: [1 chunk 64 bits] -> out: [8 chunks 512 neurons]
    l0_embed: TrinarizedSpikingLayer<1, 512, 8>,
    l1_local_temporal: TrinarizedLeakySpikingLayer<8, 512, 8>,

    // STAGE 1: Syntax & Phrase Structure
    l2_attn_syntax: TrinarizedAttentionLayer<8, 512, 8>,
    l3_ffn_up: TrinarizedSpikingLayer<8, 2048, 32>,
    l4_ffn_down: TrinarizedSpikingLayer<32, 512, 8>,

    // STAGE 2: Entity & Object Tracking (Working Memory)
    l5_scratch_entities: TrinarizedScratchpadLayer<8, 512, 8>,
    l6_leaky_scene: TrinarizedLeakySpikingLayer<8, 512, 8>,
    l7_ffn_up: TrinarizedSpikingLayer<8, 2048, 32>,
    l8_ffn_down: TrinarizedSpikingLayer<32, 512, 8>,

    // STAGE 3: Long-Range Co-Reference & Plot
    l9_attn_coref: TrinarizedAttentionLayer<8, 512, 8>,
    l10_scratch_plot: TrinarizedScratchpadLayer<8, 512, 8>,
    l11_ffn_up: TrinarizedSpikingLayer<8, 2048, 32>,
    l12_ffn_down: TrinarizedSpikingLayer<32, 512, 8>,

    // STAGE 4: Final Context Synthesis
    l13_attn_final: TrinarizedAttentionLayer<8, 512, 8>,
    l14_leaky_refine: TrinarizedLeakySpikingLayer<8, 512, 8>,
    l15_ffn_up: TrinarizedSpikingLayer<8, 2048, 32>,
    l16_ffn_down: TrinarizedSpikingLayer<32, 512, 8>,

    // STAGE 5: Readout Head (256-token TinyStories vocab)
    l17_head: TrinarizedSpikingLayer<8, 256, 4>,
}

impl NueralNet {
    pub fn new(mut seed: u64) -> Box<Self> {
        let layout = Layout::new::<Self>();
        let ptr = unsafe { alloc(layout) as *mut Self };
        if ptr.is_null() {
            handle_alloc_error(layout);
        }

        unsafe {
            addr_of_mut!((*ptr).l0_embed).write(TrinarizedSpikingLayer::new(&mut seed));
            addr_of_mut!((*ptr).l1_local_temporal).write(TrinarizedLeakySpikingLayer::new(&mut seed));

            addr_of_mut!((*ptr).l2_attn_syntax).write(TrinarizedAttentionLayer::new(&mut seed));
            addr_of_mut!((*ptr).l3_ffn_up).write(TrinarizedSpikingLayer::new(&mut seed));
            addr_of_mut!((*ptr).l4_ffn_down).write(TrinarizedSpikingLayer::new(&mut seed));

            addr_of_mut!((*ptr).l5_scratch_entities).write(TrinarizedScratchpadLayer::new(&mut seed));
            addr_of_mut!((*ptr).l6_leaky_scene).write(TrinarizedLeakySpikingLayer::new(&mut seed));
            addr_of_mut!((*ptr).l7_ffn_up).write(TrinarizedSpikingLayer::new(&mut seed));
            addr_of_mut!((*ptr).l8_ffn_down).write(TrinarizedSpikingLayer::new(&mut seed));

            addr_of_mut!((*ptr).l9_attn_coref).write(TrinarizedAttentionLayer::new(&mut seed));
            addr_of_mut!((*ptr).l10_scratch_plot).write(TrinarizedScratchpadLayer::new(&mut seed));
            addr_of_mut!((*ptr).l11_ffn_up).write(TrinarizedSpikingLayer::new(&mut seed));
            addr_of_mut!((*ptr).l12_ffn_down).write(TrinarizedSpikingLayer::new(&mut seed));

            addr_of_mut!((*ptr).l13_attn_final).write(TrinarizedAttentionLayer::new(&mut seed));
            addr_of_mut!((*ptr).l14_leaky_refine).write(TrinarizedLeakySpikingLayer::new(&mut seed));
            addr_of_mut!((*ptr).l15_ffn_up).write(TrinarizedSpikingLayer::new(&mut seed));
            addr_of_mut!((*ptr).l16_ffn_down).write(TrinarizedSpikingLayer::new(&mut seed));

            addr_of_mut!((*ptr).l17_head).write(TrinarizedSpikingLayer::new(&mut seed));

            Box::from_raw(ptr)
        }
    }

    /*
    pub fn new(mut seed: u64) -> Self {
        Self {
            l0_embed: TrinarizedSpikingLayer::new(&mut seed),
            l1_local_temporal: TrinarizedLeakySpikingLayer::new(&mut seed),
            l2_attn_syntax: TrinarizedAttentionLayer::new(&mut seed),
            l3_ffn_up: TrinarizedSpikingLayer::new(&mut seed),
            l4_ffn_down: TrinarizedSpikingLayer::new(&mut seed),
            l5_scratch_entities: TrinarizedScratchpadLayer::new(&mut seed),
            l6_leaky_scene: TrinarizedLeakySpikingLayer::new(&mut seed),
            l7_ffn_up: TrinarizedSpikingLayer::new(&mut seed),
            l8_ffn_down: TrinarizedSpikingLayer::new(&mut seed),
            l9_attn_coref: TrinarizedAttentionLayer::new(&mut seed),
            l10_scratch_plot: TrinarizedScratchpadLayer::new(&mut seed),
            l11_ffn_up: TrinarizedSpikingLayer::new(&mut seed),
            l12_ffn_down: TrinarizedSpikingLayer::new(&mut seed),
            l13_attn_final: TrinarizedAttentionLayer::new(&mut seed),
            l14_leaky_refine: TrinarizedLeakySpikingLayer::new(&mut seed),
            l15_ffn_up: TrinarizedSpikingLayer::new(&mut seed),
            l16_ffn_down: TrinarizedSpikingLayer::new(&mut seed),
            l17_head: TrinarizedSpikingLayer::new(&mut seed),
        }
    }*/

    pub fn save<P: AsRef<std::path::Path>>(&self, path: P) -> std::io::Result<()> {
        save_to_file(path, self)
    }

    pub fn load<P: AsRef<std::path::Path>>(path: P) -> std::io::Result<Box<Self>> {
        load_from_file(path)
    }

    pub fn send_tcp(&self, addr: &str) -> std::io::Result<()> {
        send_over_tcp(addr, self)
    }

    pub fn recv_tcp(bind_addr: &str) -> std::io::Result<Box<Self>> {
        recv_over_tcp(bind_addr)
    }

    pub fn full_forward(&mut self, embedded_tokens: &[u64], ws: &mut Workspace) -> [u64; 4] {
        let seq_len = embedded_tokens.len().min(CTX_LEN);
        debug_assert!(seq_len > 0, "sequence must contain at least 1 token");

        ws.reset_scratchpads();

        // STAGE 0: Embed + Local Temporal Decay (linear pass over 0..seq_len)
        for t in 0..seq_len {
            let inp = [embedded_tokens[t]];
            self.l0_embed.forward(&inp, &mut ws.seq_a[t]);
            self.l1_local_temporal.forward(&ws.seq_a[t], &mut ws.seq_b[t]);
        }

        // STAGE 1: Syntax Attention over full context + 4x FFN
        pack_attn(&ws.seq_b[..seq_len], &mut ws.attn_in[..seq_len]);
        dispatch_attn(&self.l2_attn_syntax, ws, seq_len);
        unpack_attn(&ws.attn_out[..seq_len], &mut ws.seq_a[..seq_len]);

        for t in 0..seq_len {
            self.l3_ffn_up.forward(&ws.seq_a[t], &mut ws.ffn_buf);
            self.l4_ffn_down.forward(&ws.ffn_buf, &mut ws.seq_b[t]);
        }

        // STAGE 2: Entity Scratchpad + Scene Decay + 4x FFN
        // Scratchpad state persists across t = 0..seq_len!
        for t in 0..seq_len {
            self.l5_scratch_entities.forward(
                &ws.seq_b[t],
                &mut ws.seq_a[t],
                &mut ws.scratch_entities_a,
                &mut ws.scratch_entities_b,
            );
            self.l6_leaky_scene.forward(&ws.seq_a[t], &mut ws.seq_b[t]);
            self.l7_ffn_up.forward(&ws.seq_b[t], &mut ws.ffn_buf);
            self.l8_ffn_down.forward(&ws.ffn_buf, &mut ws.seq_a[t]);
        }

        // STAGE 3: Long-Range Co-Reference Attention + Plot Scratchpad + 4x FFN
        pack_attn(&ws.seq_a[..seq_len], &mut ws.attn_in[..seq_len]);
        dispatch_attn(&self.l9_attn_coref, ws, seq_len);
        unpack_attn(&ws.attn_out[..seq_len], &mut ws.seq_b[..seq_len]);

        for t in 0..seq_len {
            self.l10_scratch_plot.forward(
                &ws.seq_b[t],
                &mut ws.seq_a[t],
                &mut ws.scratch_plot_a,
                &mut ws.scratch_plot_b,
            );
            self.l11_ffn_up.forward(&ws.seq_a[t], &mut ws.ffn_buf);
            self.l12_ffn_down.forward(&ws.ffn_buf, &mut ws.seq_b[t]);
        }

        // STAGE 4: Final Context Synthesis Attention + Refine + 4x FFN
        pack_attn(&ws.seq_b[..seq_len], &mut ws.attn_in[..seq_len]);
        dispatch_attn(&self.l13_attn_final, ws, seq_len);
        unpack_attn(&ws.attn_out[..seq_len], &mut ws.seq_a[..seq_len]);

        for t in 0..seq_len {
            self.l14_leaky_refine.forward(&ws.seq_a[t], &mut ws.seq_b[t]);
            self.l15_ffn_up.forward(&ws.seq_b[t], &mut ws.ffn_buf);
            self.l16_ffn_down.forward(&ws.ffn_buf, &mut ws.seq_a[t]);
        }

        // STAGE 5: Readout Head (only need the final token's state for next-token prediction)
        let mut output = [0u64; VOCAB_CHUNKS];
        self.l17_head.forward(&ws.seq_a[seq_len - 1], &mut output);
        output
    }

    #[inline(always)]
    fn full_mutate(&mut self, mut prng: u64, mutation_rate: u64) {
        self.l0_embed.mutate(splitmix64(&mut prng), mutation_rate);
        self.l1_local_temporal.mutate(splitmix64(&mut prng), mutation_rate);
        self.l2_attn_syntax.mutate(splitmix64(&mut prng), mutation_rate);
        self.l3_ffn_up.mutate(splitmix64(&mut prng), mutation_rate);
        self.l4_ffn_down.mutate(splitmix64(&mut prng), mutation_rate);
        self.l5_scratch_entities.mutate(splitmix64(&mut prng), mutation_rate);
        self.l6_leaky_scene.mutate(splitmix64(&mut prng), mutation_rate);
        self.l7_ffn_up.mutate(splitmix64(&mut prng), mutation_rate);
        self.l8_ffn_down.mutate(splitmix64(&mut prng), mutation_rate);
        self.l9_attn_coref.mutate(splitmix64(&mut prng), mutation_rate);
        self.l10_scratch_plot.mutate(splitmix64(&mut prng), mutation_rate);
        self.l11_ffn_up.mutate(splitmix64(&mut prng), mutation_rate);
        self.l12_ffn_down.mutate(splitmix64(&mut prng), mutation_rate);
        self.l13_attn_final.mutate(splitmix64(&mut prng), mutation_rate);
        self.l14_leaky_refine.mutate(splitmix64(&mut prng), mutation_rate);
        self.l15_ffn_up.mutate(splitmix64(&mut prng), mutation_rate);
        self.l16_ffn_down.mutate(splitmix64(&mut prng), mutation_rate);
        self.l17_head.mutate(splitmix64(&mut prng), mutation_rate);
    }

    #[inline(always)]
    fn copy_from(&mut self, src: &NueralNet) {
        unsafe {
            std::ptr::copy_nonoverlapping(src as *const NueralNet, self as *mut NueralNet, 1);
        }
    }
}

fn main() {
    let mut network: NueralNet = *NueralNet::new(rand::random());
    let mut ws = Workspace::new();
    let tokens: [u64; 16] = [0; 16]; // input

    let logits: [u64; 4] = network.full_forward(&tokens, &mut ws);
    println!("{:?}", logits[0]);


    println!("Tokenizing dataset...");
    let corpus = corpus_to_tokens("../datasets/tinystories-train-small-mit.txt");
    println!("Tokenized!");
    //println!("{:?}", corpus);
}
