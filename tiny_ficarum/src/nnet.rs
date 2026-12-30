use krak_net_ml::fs_net_helpers::*;
use krak_net_ml::prng_helpers::*;
use krak_net_ml::ternary_ml::TrinarizedAttentionLayer;
use krak_net_ml::ternary_ml::TrinarizedSpikingLayer;

#[repr(C, align(64))]
pub struct NeuralNet {
    pub l0: TrinarizedSpikingLayer<4, 512, 8>,
    pub l1: TrinarizedAttentionLayer<8, 512, 8>,
    pub l2: TrinarizedSpikingLayer<8, 1024, 16>,
    pub l3: TrinarizedSpikingLayer<16, 1024, 16>,
    pub l4: TrinarizedSpikingLayer<16, 512, 8>,
    pub l5: TrinarizedSpikingLayer<8, 256, 4>,
    pub l6: TrinarizedSpikingLayer<4, 128, 2>,
    pub l7: TrinarizedSpikingLayer<2, 64, 1>,
}

impl NeuralNet {
    pub fn new() {}
    pub fn full_forward() {}
    pub fn mutate(&mut self, prng: u64) {}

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
}
