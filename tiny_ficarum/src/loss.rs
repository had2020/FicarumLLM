use crate::nnet::*;

#[inline(always)]
pub fn eval_loss(net: &mut NeuralNet, dataset: &[u64; 256]) -> u32 {
    let mut total_err: u32 = 0;
    let mut ptr: u8 = 0;

    for _ in 0..32 {
        let mut window = [0u64; 8];
        for i in 0..8 {
            window[i] = dataset[ptr.wrapping_add(i as u8) as usize];
        }

        let target: u64 = dataset[ptr.wrapping_add(8) as usize];
        let out: u64 = net.full_forward(window);

        let pred_k = out.count_ones().clamp(1, 53) as i32;
        let targ_k = target.count_ones() as i32;
        total_err += pred_k.abs_diff(targ_k);

        ptr = ptr.wrapping_add(8);
    }

    total_err
}
