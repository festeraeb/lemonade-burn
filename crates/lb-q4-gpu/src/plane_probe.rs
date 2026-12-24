//! The plane (subgroup) width a card really runs our kernels with.
//!
//! RDNA cards report a range (32 to 64) and the driver picks the width of a pipeline that asks for none: RADV takes 64, or 32 with
//! `RADV_PERFTEST=cswave32`. Our 32-wide kernels were switched off on such a card because only the top of the range was read. This
//! runs one tiny kernel and counts, so the kernels are picked by what happens and not by what is reported.

use cubecl::client::Client;
use cubecl::prelude::*;
use cubecl::server::Handle;

/// Units of the probe's cube: two planes of 32, or one of 64 (RADV runs cubes of 32 or fewer units 32 wide whatever its default).
const CUBE: usize = 64;

#[cube(launch)]
fn plane_probe_kernel(out: &mut [u32]) {
    let i = UNIT_POS as usize * 3usize;
    out[i] = plane_sum(1u32);
    out[i + 1usize] = PLANE_DIM;
    out[i + 2usize] = UNIT_POS_PLANE;
}

/// The width from the probe's rows (units counted, `PLANE_DIM`, lane) if every unit agrees and lanes follow the unit order, which the kernels rely on.
fn width_of(rows: &[u32]) -> Result<u32, String> {
    let w = rows[0];
    for (u, r) in rows.chunks_exact(3).enumerate() {
        if w == 0 || r[0] != w || r[1] != w || r[2] != u as u32 % w {
            return Err(format!("unit {u}: {} units counted, PLANE_DIM {}, lane {} (unit 0 counted {w})", r[0], r[1], r[2]));
        }
    }
    Ok(w)
}

/// Run the probe. An error means the width is not to be relied on: keep what the driver reports.
pub fn measure(client: &Client) -> Result<u32, String> {
    let n = CUBE * 3;
    let h: Handle = client.create(cubecl::bytes::Bytes::from_elems(vec![0u32; n]));
    plane_probe_kernel::launch(client, CubeCount::new_single(), CubeDim::new_1d(CUBE as u32), unsafe { BufferArg::from_raw_parts(h.clone(), n) });
    let b = client.read(vec![h]).map_err(|e| format!("plane probe: {e:?}"))?;
    width_of(&u32::from_bytes(&b[0])[..n])
}

#[cfg(test)]
mod tests {
    use super::width_of;

    fn rows(w: u32, said: u32) -> Vec<u32> {
        (0..64u32).flat_map(|u| [w, said, u % w]).collect()
    }

    #[test]
    fn takes_the_counted_width_only_when_all_agree() {
        assert_eq!(width_of(&rows(32, 32)), Ok(32));
        assert_eq!(width_of(&rows(64, 64)), Ok(64));
        // the driver runs 32 but the shader is told 64: the kernels divide by PLANE_DIM, so this must not pass
        assert!(width_of(&rows(32, 64)).is_err());
        let mut r = rows(32, 32);
        r[3 * 5 + 2] = 9;
        assert!(width_of(&r).is_err());
        assert!(width_of(&vec![0; 192]).is_err());
    }
}
