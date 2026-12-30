use krak_net_ml::cross_talk::{ca_rule110, majority_gate, residua_xor};
use krak_net_ml::fs_net_helpers::*;
use krak_net_ml::non_diff_ml::SoftMISCVmLayer;
use krak_net_ml::prng_helpers::splitmix64;
use krak_net_ml::ternary_ml::TrinarizedSpikingLayer;
use krak_net_ml::ternary_tessellation::{ChunkXorDelta, SweepSchedule};

#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct NeuralNet {
    pub l0: TrinarizedSpikingLayer<8, 512, 8>,
    pub l1: TrinarizedSpikingLayer<8, 512, 8>,
    pub l2: SoftMISCVmLayer<8, 512, 8>,
    pub l3: TrinarizedSpikingLayer<8, 512, 8>,
    pub l4: TrinarizedSpikingLayer<8, 512, 8>,
    pub l5: TrinarizedSpikingLayer<8, 256, 4>,
    pub l6: TrinarizedSpikingLayer<4, 128, 2>,
    pub l7: TrinarizedSpikingLayer<2, 64, 1>,
}

impl NeuralNet {
    pub fn new(mut seed: u64) -> Self {
        Self {
            l0: TrinarizedSpikingLayer::new(&mut seed),
            l1: TrinarizedSpikingLayer::new(&mut seed),
            l2: SoftMISCVmLayer::new(),
            l3: TrinarizedSpikingLayer::new(&mut seed),
            l4: TrinarizedSpikingLayer::new(&mut seed),
            l5: TrinarizedSpikingLayer::new(&mut seed),
            l6: TrinarizedSpikingLayer::new(&mut seed),
            l7: TrinarizedSpikingLayer::new(&mut seed),
        }
    }
    pub fn full_forward(&mut self, inputs: [u64; 8]) -> u64 {
        let mut h_buf_512_0 = [0_u64; 8];
        let mut h_buf_512_1 = [0_u64; 8];
        let mut h_buf_256_0 = [0_u64; 4];
        let mut h_buf_128_0 = [0_u64; 2];
        let mut h_buf_64_0 = [0_u64; 1];

        self.l0.forward(&inputs, &mut h_buf_512_0);

        self.l1.forward(&h_buf_512_0, &mut h_buf_512_1);
        residua_xor(&mut h_buf_512_1, &h_buf_512_0);

        self.l2.forward(&h_buf_512_1, &mut h_buf_512_0);
        residua_xor(&mut h_buf_512_0, &h_buf_512_1);

        self.l3.forward(&h_buf_512_0, &mut h_buf_512_1);
        ca_rule110(&mut h_buf_512_1, &h_buf_512_0);

        self.l4.forward(&h_buf_512_1, &mut h_buf_512_0);
        residua_xor(&mut h_buf_512_0, &h_buf_512_1);

        self.l5.forward(&h_buf_512_0, &mut h_buf_256_0);
        for i in 0..4 {
            h_buf_256_0[i] ^= h_buf_512_0[i] ^ h_buf_512_0[i + 4];
        }

        self.l6.forward(&h_buf_256_0, &mut h_buf_128_0);
        for i in 0..2 {
            h_buf_128_0[i] ^= h_buf_256_0[i] ^ h_buf_256_0[i + 2];
        }

        self.l7.forward(&h_buf_128_0, &mut h_buf_64_0);
        h_buf_64_0[0] ^ h_buf_128_0[0] ^ h_buf_128_0[1]
    }
    pub fn mutate(&mut self, prng: u64, mutation_rate: u64) -> u64 {
        let mut prng = prng;
        self.l0.mutate(prng, mutation_rate);
        splitmix64(&mut prng);
        self.l1.mutate(prng, mutation_rate);
        splitmix64(&mut prng);
        self.l3.mutate(prng, mutation_rate);
        splitmix64(&mut prng);
        self.l4.mutate(prng, mutation_rate);
        splitmix64(&mut prng);
        self.l5.mutate(prng, mutation_rate);
        splitmix64(&mut prng);
        self.l6.mutate(prng, mutation_rate);
        splitmix64(&mut prng);
        self.l7.mutate(prng, mutation_rate);
        return splitmix64(&mut prng);
    }

    //pub fn tessellation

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

    #[inline]
    pub fn tessellate_step(
        &mut self,
        prng: u64,
        active_mask: u64,
        rewire_rate_u8: u8,
    ) -> (u64, [ChunkXorDelta; 7]) {
        let mut rng = prng;
        let mut deltas = [ChunkXorDelta::identity(); 7];

        macro_rules! step_layer {
            ($idx:expr, $layer:expr, $in_chunks:expr, $out_neurons:expr) => {{
                let r = splitmix64(&mut rng);
                let neuron = (r as usize) & ($out_neurons - 1);
                let chunk = ((r >> 16) as usize) & ($in_chunks - 1);
                let mode = ((r >> 32) & 0xFF) as u8;

                deltas[$idx] = if mode < rewire_rate_u8 {
                    $layer.rewire_synapse(neuron, chunk, &mut rng)
                } else {
                    $layer.mutate_active_chunk(neuron, chunk, active_mask, &mut rng)
                };
            }};
        }

        step_layer!(0, self.l0, 8, 512);
        step_layer!(1, self.l1, 8, 512);
        step_layer!(2, self.l3, 8, 512);
        step_layer!(3, self.l4, 8, 512);
        step_layer!(4, self.l5, 8, 256);
        step_layer!(5, self.l6, 4, 128);
        step_layer!(6, self.l7, 2, 64);

        (splitmix64(&mut rng), deltas)
    }

    #[inline(always)]
    pub fn rollback_tessellation(&mut self, deltas: [ChunkXorDelta; 7]) {
        self.l0.xor_toggle_delta(deltas[0]);
        self.l1.xor_toggle_delta(deltas[1]);
        self.l3.xor_toggle_delta(deltas[2]);
        self.l4.xor_toggle_delta(deltas[3]);
        self.l5.xor_toggle_delta(deltas[4]);
        self.l6.xor_toggle_delta(deltas[5]);
        self.l7.xor_toggle_delta(deltas[6]);
    }
}
