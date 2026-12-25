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
}

fn main() {
    println!("Tokenizing dataset...");
    let corpus = corpus_to_tokens("../datasets/tinystories-train-small-mit.txt");
    println!("Tokenized!");
    //println!("{:?}", corpus);
}
