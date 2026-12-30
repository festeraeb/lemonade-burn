//! Pictures inside a sequence ([`lb_pics`]), and the rotation of this family for their cells.

pub use lb_pics::*;

/// [`lb_qwen35::rope_neox_raw`] for a cell with a place: the pairs take time, row and column in turn. Text is left to that function.
pub(crate) fn rope(x: &mut [f32], at: At, n_rot: usize, base: f32) {
    if at[0] == at[1] && at[0] == at[2] {
        return lb_qwen35::rope_neox_raw(x, at[0] as usize, n_rot, base);
    }
    let half = n_rot / 2;
    let ts = base.powf(-2.0 / n_rot as f32);
    let mut th = at.map(|v| v as f32);
    for i in 0..half {
        let (s, c) = th[i % 3].sin_cos();
        let (x0, x1) = (x[i], x[i + half]);
        x[i] = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
        th.iter_mut().for_each(|t| *t *= ts);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_parts_turn_as_text_does() {
        let x: Vec<f32> = (0..128).map(|i| (i as f32 * 0.37).sin()).collect();
        let (mut a, mut b) = (x.clone(), x.clone());
        rope(&mut a, [77; 3], 64, 1e7);
        lb_qwen35::rope_neox_raw(&mut b, 77, 64, 1e7);
        assert_eq!(a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), b.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        // the time part alone moves only pairs 0, 3, 6, ...
        let mut c = x.clone();
        rope(&mut c, [78, 77, 77], 64, 1e7);
        assert!((0..32).all(|i| i % 3 == 0 || c[i].to_bits() == b[i].to_bits()));
        assert!(c[0] != b[0]);
    }
}
