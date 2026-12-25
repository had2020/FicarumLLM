use common::*;
mod parsing;
use krak_net_ml::fs_net_helpers::{load_from_file, recv_over_tcp, save_to_file, send_over_tcp};
use krak_net_ml::prng_helpers::splitmix64;
use krak_net_ml::ternary_ml::{
    TrinarizedAttentionLayer, TrinarizedLeakySpikingLayer, TrinarizedScratchpadLayer,
    TrinarizedSpikingLayer,
};
use parsing::*;

#[repr(C, align(64))]
pub struct NueralNet {
    //  STAGE 0: Input Projection & Local N-Gram Decay
    // in: [1 chunk 64 bits] -> out: [8 chunks 512 neurons]
    l0_embed: TrinarizedSpikingLayer<1, 512, 8>,
    // Tracks immediate recent token history via membrane potential decay
    l1_local_temporal: TrinarizedLeakySpikingLayer<8, 512, 8>,

    //  STAGE 1: Syntax & Phrase Structure
    // Mixes tokens horizontally to resolve grammar and local dependencies
    l2_attn_syntax: TrinarizedAttentionLayer<8, 512, 8>,
    // in: [8 chunks 512 bits] -> out: [16 chunks 1024 neurons]
    l3_ffn_up: TrinarizedSpikingLayer<8, 1024, 16>,
    // in: [16 chunks 1024 bits] -> out: [8 chunks 512 neurons]
    l4_ffn_down: TrinarizedSpikingLayer<16, 512, 8>,

    //  STAGE 2: Entity & Object Tracking (Working Memory)
    // Read/write gates latch onto characters, objects, and attributes
    l5_scratch_entities: TrinarizedScratchpadLayer<8, 512, 8>,
    // Smoothly decays older scene context as the story moves forward
    l6_leaky_scene: TrinarizedLeakySpikingLayer<8, 512, 8>,
    // in: [8 chunks 512 bits] -> out: [16 chunks 1024 neurons]
    l7_ffn_up: TrinarizedSpikingLayer<8, 1024, 16>,
    // in: [16 chunks 1024 bits] -> out: [8 chunks 512 neurons]
    l8_ffn_down: TrinarizedSpikingLayer<16, 512, 8>,

    //  STAGE 3: Long-Range Co-Reference & Plot
    // Connects pronouns ("she", "it") back to entities from earlier sentences
    l9_attn_coref: TrinarizedAttentionLayer<8, 512, 8>,
    // Tracks higher-level narrative state (conflict -> resolution)
    l10_scratch_plot: TrinarizedScratchpadLayer<8, 512, 8>,
    // in: [8 chunks 512 bits] -> out: [16 chunks 1024 neurons]
    l11_ffn_up: TrinarizedSpikingLayer<8, 1024, 16>,
    // in: [16 chunks 1024 bits] -> out: [8 chunks 512 neurons]
    l12_ffn_down: TrinarizedSpikingLayer<16, 512, 8>,

    //  STAGE 4: Final Context Synthesis
    // Last pass over the sequence to align tone and ending cues
    l13_attn_final: TrinarizedAttentionLayer<8, 512, 8>,
    // Stabilizes output spikes before readout
    l14_leaky_refine: TrinarizedLeakySpikingLayer<8, 512, 8>,
    // in: [8 chunks 512 bits] -> out: [16 chunks 1024 neurons]
    l15_ffn_up: TrinarizedSpikingLayer<8, 1024, 16>,
    // in: [16 chunks 1024 bits] -> out: [8 chunks 512 neurons]
    l16_ffn_down: TrinarizedSpikingLayer<16, 512, 8>,

    //  STAGE 5: Readout Head
    // in: [8 chunks 512 bits] -> out: [4 chunks 256 neurons (byte-level vocab)]
    // Swap to <8, 512, 8> if using a 512-token tiny BPE vocabulary
    l17_head: TrinarizedSpikingLayer<8, 256, 4>,
}

impl NueralNet {
    fn new(mut seed: u64) -> Self {
        Self {
            l0: BinarizedSTELayer::new(&mut seed), // use the real layers here
            l1: BinarizedSTELayer::new(&mut seed),
            l2: BinarizedSTELayer::new(&mut seed),
        }
    }

    fn save<P: AsRef<std::path::Path>>(&self, path: P) -> std::io::Result<()> {
        save_to_file(path, self)
    }

    fn load<P: AsRef<std::path::Path>>(path: P) -> std::io::Result<Box<Self>> {
        load_from_file(path)
    }

    fn send_tcp(&self, addr: &str) -> std::io::Result<()> {
        send_over_tcp(addr, self)
    }

    fn recv_tcp(bind_addr: &str) -> std::io::Result<Box<Self>> {
        recv_over_tcp(bind_addr)
    }

    #[inline(always)]
    fn full_forward(&mut self, inputs: [u64; 1]) -> u64 {
        let mut hidden0: [u64; 8] = [0; 8];
        let mut hidden1: [u64; 8] = [0; 8];
        let mut hidden2: [u64; 8] = [0; 8];
        let mut hidden3: [u64; 16] = [0; 16];
        let mut hidden4: [u64; 8] = [0; 8];
        let mut hidden5: [u64; 8] = [0; 8];
        let mut hidden6: [u64; 8] = [0; 8];
        let mut hidden7: [u64; 16] = [0; 16];
        let mut hidden8: [u64; 8] = [0; 8];
        let mut hidden9: [u64; 8] = [0; 8];
        let mut hidden10: [u64; 8] = [0; 8];
        let mut hidden11: [u64; 16] = [0; 16];
        let mut hidden12: [u64; 8] = [0; 8];
        let mut hidden13: [u64; 8] = [0; 8];
        let mut hidden14: [u64; 8] = [0; 8];
        let mut hidden15: [u64; 16] = [0; 16];
        let mut hidden16: [u64; 8] = [9; 8];
        let mut output: [u64; 4] = [0; 4];

        self.l0_embed.forward(&inputs, &mut hidden0);
        self.l1_local_temporal.forward(&hidden0, &mut hidden1);
        self.l2_attn_syntax.forward(&hidden1, &mut hidden2);
        self.l3_ffn_up.forward(&hidden2, &mut hidden3);
        self.l4_ffn_down.forward(&hidden3, &mut hidden4);
        self.l5_scratch_entities.forward(&hidden4, &mut hidden5);
        self.l6_leaky_scene.forward(&hidden5, &mut hidden6);
        self.l7_ffn_up.forward(&hidden6, &mut hidden7);
        self.l8_ffn_down.forward(&hidden7, &mut hidden8);
        self.l9_attn_coref.forward(&hidden8, &mut hidden9);
        self.l10_scratch_plot.forward(&hidden9, &mut hidden10);
        self.l11_ffn_up.forward(&hidden10, &mut hidden11);
        self.l12_ffn_down.forward(&hidden11, &mut hidden12);
        self.l13_attn_final.forward(&hidden12, &mut hidden13);
        self.l14_leaky_refine.forward(&hidden13, &mut hidden0);
        self.l15_ffn_up.forward(&hidden0, &mut hidden1);
        self.l16_ffn_down.forward(&hidden1, &mut hidden2);
        self.l17_head.forward(&hidden2, &output);

        output[0]
    }

    #[inline(always)]
    fn full_mutate(&mut self, prng: u64, mutation_rate: u64) {
        self.l0_embed.mutate(prng, mutation_rate);
        self.l1_local_temporal.mutate(prng, mutation_rate);
        self.l2_attn_syntax.mutate(prng, mutation_rate);
        self.l3_ffn_up.mutate(prng, mutation_rate);
        self.l4_ffn_down.mutate(prng, mutation_rate);
        self.l5_scratch_entities.mutate(prng, mutation_rate);
        self.l6_leaky_scene.mutate(prng, mutation_rate);
        self.l7_ffn_up.mutate(prng, mutation_rate);
        self.l8_ffn_down.mutate(prng, mutation_rate);
        self.l9_attn_coref.mutate(prng, mutation_rate);
        self.l10_scratch_plot.mutate(prng, mutation_rate);
        self.l11_ffn_up.mutate(prng, mutation_rate);
        self.l12_ffn_down.mutate(prng, mutation_rate);
        self.l13_attn_final.mutate(prng, mutation_rate);
        self.l14_leaky_refine.mutate(prng, mutation_rate);
        self.l15_ffn_up.mutate(prng, mutation_rate);
        self.l16_ffn_down.mutate(prng, mutation_rate);
    }

    #[inline(always)]
    fn copy_from(&mut self, src: &NueralNet) {
        unsafe {
            std::ptr::copy_nonoverlapping(src as *const NueralNet, self as *mut NueralNet, 1);
        }
    }
}

fn main() {
    println!("Tokenizing dataset...");
    let corpus = corpus_to_tokens("../datasets/tinystories-train-small-mit.txt");
    println!("Tokenized!");
    //println!("{:?}", corpus);
}
