//! The gather attention of a prompt batch (`qsa_heads.rs`) in half precision, part of [`Gpu::set_half_read`]. A token reads 2,052 key and value
//! rows a key/value head; as f32 that is 4 MB, and the card's memory sets the speed. Here the cache of a layer is packed to f16 once a batch, a
//! lane takes eight numbers of a row in one read, and planes share out the keys in both halves of the work. Products and short sums (8 numbers of a
//! key, 16 values) are f16, everything after that f32: close to the f32 form, not equal to it.

use crate::qsa_heads::halve;
use crate::qsa_rows::QsaGeom;
use crate::qwen_ops::sigmoid_pub;
use crate::store::Gpu;
use cubecl::prelude::*;

type Handle = cubecl::server::Handle;
type V4F = Vector<f32, Const<4>>;
type V4U = Vector<u32, Const<4>>;
type V2H = Vector<half::f16, Const<2>>;
type V2F = Vector<f32, Const<2>>;

/// Keys whose scores are in shared memory at a time (8 heads each).
const KT: usize = 512;

#[cube]
pub(crate) fn pair(a: f32, b: f32) -> V2H {
    let mut h = V2H::new(half::f16::cast_from(a));
    h.insert(1usize, half::f16::cast_from(b));
    h
}

/// `out[i]` = the eight f32 `x[2 i], x[2 i + 1]` as f16.
#[cube(launch_unchecked)]
fn pack_half_kernel(x: &[V4F], out: &mut [V4U], n: u32) {
    let i = ABSOLUTE_POS;
    if i < n as usize {
        let (a, b) = (x[2usize * i], x[2usize * i + 1usize]);
        let mut v = V4U::new(u32::reinterpret(pair(a.extract(0usize), a.extract(1usize))));
        v.insert(1usize, u32::reinterpret(pair(a.extract(2usize), a.extract(3usize))));
        v.insert(2usize, u32::reinterpret(pair(b.extract(0usize), b.extract(1usize))));
        v.insert(3usize, u32::reinterpret(pair(b.extract(2usize), b.extract(3usize))));
        out[i] = v;
    }
}

/// A cube (256 units, 8 planes) a (key/value head, token) for its eight query heads. Lane `l` has numbers `8 l .. 8 l + 8` of a row; plane `w` takes the keys
/// `w, w + 8, ..` of a tile, four at a time so that their reads overlap.
#[cube(launch_unchecked)]
fn qsa_half_kernel(
    q: &[V4F], kc: &[V4U], vc: &[V4U], gate: &[V4F], out: &mut [V4F], sel: &[u32], pp: &[u32],
    #[comptime] nh: usize, #[comptime] nkv: usize, #[comptime] kp: usize, #[comptime] n_top: usize, #[comptime] smax: usize,
) {
    let kvh = CUBE_POS_X as usize;
    let tok = CUBE_POS_Y as usize;
    let u = UNIT_POS as usize;
    let lane = u % 32usize;
    let w = u / 32usize;
    let pos1 = pp[0] as usize + tok + 1usize;
    let nv = pos1 / kp;
    let mut n = pos1;
    if nv > n_top {
        n = n_top * kp + (pos1 - nv * kp);
    }
    let sb = tok * smax;
    // rows of 256 numbers = 64 fours
    let qb = (tok * nh + kvh * 8usize) * 64usize;
    let mut sc = Shared::<[V4F]>::new_slice(comptime!(2usize * KT));
    let mut sm = Shared::<[V4F]>::new_slice(256usize);
    let mut qr = Array::<V2H>::new(32usize);
    #[unroll]
    for h in 0..8usize {
        #[unroll]
        for j in 0..2usize {
            let v = q[qb + h * 64usize + 2usize * lane + j] * V4F::new(0.0625f32);
            qr[h * 4usize + 2usize * j] = pair(v.extract(0usize), v.extract(1usize));
            qr[h * 4usize + 2usize * j + 1usize] = pair(v.extract(2usize), v.extract(3usize));
        }
    }
    let least = V4F::new(-3.0e38f32);
    let zero = V4F::new(0.0f32);
    let none = V2H::new(half::f16::new(0.0f32));
    let (mut m0, mut m1, mut l0, mut l1) = (least, least, zero, zero);
    let mut o = Array::<f32>::new(64usize);
    #[unroll]
    for i in 0..64usize {
        o[i] = 0.0f32;
    }
    let mut p = Array::<f32>::new(8usize);
    let mut rows = Array::<V4U>::new(4usize);
    let mut t0 = 0usize;
    while t0 < n {
        let mut tn = n - t0;
        if tn > KT {
            tn = KT;
        }
        let last = tn - 1usize;
        let mut t = w;
        while t < tn {
            #[unroll]
            for c in 0..4usize {
                let i = min(t + 8usize * c, last);
                rows[c] = kc[(sel[sb + t0 + i] as usize * nkv + kvh) * 32usize + lane];
            }
            #[unroll]
            for c in 0..4usize {
                let k = rows[c];
                #[unroll]
                for h in 0..8usize {
                    let mut a = V2H::reinterpret(k.extract(0usize)) * qr[h * 4usize];
                    #[unroll]
                    for j in 1..4usize {
                        a = fma(V2H::reinterpret(k.extract(j)), qr[h * 4usize + j], a);
                    }
                    let f = V2F::cast_from(a);
                    p[h] = f.extract(0usize) + f.extract(1usize);
                }
                halve(&mut p, 4usize, 1u32);
                halve(&mut p, 2usize, 2u32);
                halve(&mut p, 1usize, 4u32);
                let mut v = p[0usize];
                v += plane_shuffle_xor(v, 8u32);
                v += plane_shuffle_xor(v, 16u32);
                // lane bits 1, 2, 4 = bits 4, 2, 1 of the head: lanes 0 and 1 gather heads 0-3 and 4-7
                let mut s = V4F::new(v);
                s.insert(1usize, plane_shuffle_xor(v, 4u32));
                s.insert(2usize, plane_shuffle_xor(v, 2u32));
                s.insert(3usize, plane_shuffle_xor(v, 6u32));
                if lane < 2usize && t + 8usize * c < tn {
                    sc[2usize * (t + 8usize * c) + lane] = s;
                }
            }
            t += 32usize;
        }
        sync_cube();
        // even units take heads 0-3, odd ones 4-7
        let mut mx = least;
        let mut i = u;
        while i < 2usize * tn {
            mx = max(mx, sc[i]);
            i += 256usize;
        }
        sm[u] = mx;
        sync_cube();
        let mut st = 128usize;
        while st > 1usize {
            if u < st {
                sm[u] = max(sm[u], sm[u + st]);
            }
            sync_cube();
            st = st / 2usize;
        }
        let n0 = max(m0, sm[0usize]);
        let n1 = max(m1, sm[1usize]);
        sync_cube();
        let f0 = Exp::exp(m0 - n0);
        let f1 = Exp::exp(m1 - n1);
        l0 = l0 * f0;
        l1 = l1 * f1;
        m0 = n0;
        m1 = n1;
        #[unroll]
        for h in 0..4usize {
            #[unroll]
            for d in 0..8usize {
                o[h * 8usize + d] *= f0.extract(h);
                o[(h + 4usize) * 8usize + d] *= f1.extract(h);
            }
        }
        let mut mine = m0;
        if u % 2usize == 1usize {
            mine = m1;
        }
        let mut sum = zero;
        let mut i = u;
        while i < 2usize * tn {
            let e = Exp::exp(sc[i] - mine);
            sc[i] = e;
            sum += e;
            i += 256usize;
        }
        sm[u] = sum;
        sync_cube();
        let mut st = 128usize;
        while st > 1usize {
            if u < st {
                sm[u] = sm[u] + sm[u + st];
            }
            sync_cube();
            st = st / 2usize;
        }
        l0 += sm[0usize];
        l1 += sm[1usize];
        // 16 keys a plane at a time in f16, then to f32
        let mut t = w;
        while t < tn {
            let mut acc = Array::<V2H>::new(32usize);
            #[unroll]
            for i in 0..32usize {
                acc[i] = none;
            }
            #[unroll]
            for r in 0..4usize {
                let b = t + 32usize * r;
                if b < tn {
                    #[unroll]
                    for c in 0..4usize {
                        let i = min(b + 8usize * c, last);
                        rows[c] = vc[(sel[sb + t0 + i] as usize * nkv + kvh) * 32usize + lane];
                    }
                    #[unroll]
                    for c in 0..4usize {
                        let i = min(b + 8usize * c, last);
                        let there = b + 8usize * c < tn;
                        let e0 = select(there, sc[2usize * i], zero);
                        let e1 = select(there, sc[2usize * i + 1usize], zero);
                        #[unroll]
                        for h in 0..8usize {
                            let e = if comptime!(h < 4usize) { e0.extract(comptime!(h % 4usize)) } else { e1.extract(comptime!(h % 4usize)) };
                            let e = V2H::new(half::f16::cast_from(e));
                            #[unroll]
                            for j in 0..4usize {
                                acc[h * 4usize + j] = fma(V2H::reinterpret(rows[c].extract(j)), e, acc[h * 4usize + j]);
                            }
                        }
                    }
                }
            }
            #[unroll]
            for i in 0..32usize {
                let f = V2F::cast_from(acc[i]);
                o[2usize * i] += f.extract(0usize);
                o[2usize * i + 1usize] += f.extract(1usize);
            }
            t += 128usize;
        }
        sync_cube();
        t0 += KT;
    }
    // the planes' parts, two heads at a time through shared memory
    #[unroll]
    for g in 0..4usize {
        #[unroll]
        for a in 0..4usize {
            let b = comptime!(g * 16usize + a * 4usize);
            let mut v = V4F::new(o[b]);
            v.insert(1usize, o[b + 1usize]);
            v.insert(2usize, o[b + 2usize]);
            v.insert(3usize, o[b + 3usize]);
            sc[u * 4usize + a] = v;
        }
        sync_cube();
        if u < 128usize {
            let mut v = sc[u];
            #[unroll]
            for x in 1..8usize {
                v += sc[u + x * 128usize];
            }
            let a = u % 4usize;
            let l = if comptime!(g < 2usize) { l0 } else { l1 };
            let d = select(a < 2usize, l.extract(comptime!(2usize * (g % 2usize))), l.extract(comptime!(2usize * (g % 2usize) + 1usize)));
            let at = qb + (2usize * g + a / 2usize) * 64usize + (u / 4usize) * 2usize + a % 2usize;
            let z = gate[at];
            let mut s = V4F::new(sigmoid_pub(z.extract(0usize)));
            s.insert(1usize, sigmoid_pub(z.extract(1usize)));
            s.insert(2usize, sigmoid_pub(z.extract(2usize)));
            s.insert(3usize, sigmoid_pub(z.extract(3usize)));
            out[at] = v / V4F::new(d) * s;
        }
        sync_cube();
    }
}

impl Gpu {
    /// [`Gpu::qsa_attention_rows`] in half precision (the caller has asked `qsa_heads_ok`); `end` = keys in the cache after this batch.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qsa_half(&self, qo: &Handle, gate: &Handle, kc: &Handle, vc: &Handle, sel: &Handle, pp: &Handle, end: usize, m: usize, (nh, nkv, cap): (usize, usize, usize), ge: QsaGeom) -> Handle {
        let hd = 256;
        let smax = ge.smax();
        let out = self.scratch(m * nh * hd * 4);
        let n = end * nkv * hd / 8;
        let pack = |x: &Handle| {
            // one size for every batch: the pool finds it again
            let h = self.scratch(cap * nkv * hd * 2);
            unsafe {
                pack_half_kernel::launch_unchecked(&self.client, crate::cube_count(n, 256), CubeDim::new_1d(256), BufferArg::from_raw_parts(x.clone(), 2 * n), BufferArg::from_raw_parts(h.clone(), n), n as u32);
            }
            h
        };
        let (k, v) = (pack(kc), pack(vc));
        let l = m * nh * hd / 4;
        unsafe {
            qsa_half_kernel::launch_unchecked(
                &self.client, CubeCount::Static(nkv as u32, m as u32, 1), CubeDim::new_1d(256),
                BufferArg::from_raw_parts(qo.clone(), l), BufferArg::from_raw_parts(k, n), BufferArg::from_raw_parts(v, n), BufferArg::from_raw_parts(gate.clone(), l),
                BufferArg::from_raw_parts(out.clone(), l), BufferArg::from_raw_parts(sel.clone(), m * smax), BufferArg::from_raw_parts(pp.clone(), 2), nh, nkv, ge.kp, ge.n_top, smax,
            );
            self.tr("qsa_half", 0);
        }
        out
    }
}
