//! From file bytes to the pixels of a tower.

use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader};
use rayon::prelude::*;
use std::io::Cursor;

/// An 8-bit RGB picture, rows from the top.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    pub w: usize,
    pub h: usize,
    pub rgb: Vec<u8>,
}

/// What a picture from outside may be.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub max_bytes: usize,
    /// width x height of the file, before it is resized
    pub max_pixels: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self { max_bytes: 20 << 20, max_pixels: 64_000_000 }
    }
}

impl Picture {
    /// A PNG or JPEG file. The size is read from the header and checked before any pixel is decoded. A photo's EXIF orientation is applied
    /// (llama.cpp ignores it); an alpha channel is dropped, as llama.cpp does.
    pub fn decode(bytes: &[u8], lim: Limits) -> Result<Picture, String> {
        if bytes.len() > lim.max_bytes {
            return Err(format!("the picture has {} bytes, at most {} are taken", bytes.len(), lim.max_bytes));
        }
        let r = ImageReader::new(Cursor::new(bytes)).with_guessed_format().map_err(|e| format!("the picture cannot be read: {e}"))?;
        if !matches!(r.format(), Some(ImageFormat::Png | ImageFormat::Jpeg)) {
            return Err("the picture is neither a PNG nor a JPEG file".into());
        }
        // the decoder fills a JPEG that breaks off with grey: its end mark must come after its last scan
        let last = |m: u8| bytes.windows(2).rposition(|w| w == [0xFF, m]);
        if r.format() == Some(ImageFormat::Jpeg) && last(0xD9) < last(0xDA) {
            return Err("the picture cannot be read: the JPEG file breaks off".into());
        }
        let mut d = r.into_decoder().map_err(|e| format!("the picture cannot be read: {e}"))?;
        let (w, h) = d.dimensions();
        if w == 0 || h == 0 || w as usize * h as usize > lim.max_pixels {
            return Err(format!("the picture is {w} x {h}, at most {} pixels are taken", lim.max_pixels));
        }
        let o = d.orientation().map_err(|e| format!("the picture cannot be read: {e}"))?;
        let mut im = DynamicImage::from_decoder(d).map_err(|e| format!("the picture cannot be read: {e}"))?;
        im.apply_orientation(o);
        let im = im.into_rgb8();
        Ok(Picture { w: im.width() as usize, h: im.height() as usize, rgb: im.into_raw() })
    }

    /// Bicubic resampling with antialiasing as Pillow and llama.cpp do it: weights in 22-bit fixed point, first along the rows, then down
    /// the columns; a direction whose size stays is not touched.
    pub fn resize(&self, w: usize, h: usize) -> Picture {
        let mut cur = self.clone();
        if w != self.w {
            let f = Filter::new(self.w, w);
            let mut out = vec![0u8; w * cur.h * 3];
            out.par_chunks_exact_mut(w * 3).zip(cur.rgb.par_chunks_exact(cur.w * 3)).for_each(|(dst, src)| {
                for (x, px) in dst.chunks_exact_mut(3).enumerate() {
                    let (lo, k) = f.at(x);
                    for (c, o) in px.iter_mut().enumerate() {
                        let mut s = 1i32 << (PRECISION - 1);
                        for (i, k) in k.iter().enumerate() {
                            s = s.wrapping_add(src[(lo + i) * 3 + c] as i32 * k);
                        }
                        *o = clip8(s);
                    }
                }
            });
            cur = Picture { w, h: cur.h, rgb: out };
        }
        if h != self.h {
            let f = Filter::new(self.h, h);
            let n = cur.w * 3;
            let mut out = vec![0u8; n * h];
            out.par_chunks_exact_mut(n).enumerate().for_each(|(y, dst)| {
                let (lo, k) = f.at(y);
                let mut acc = vec![1i32 << (PRECISION - 1); n];
                for (i, k) in k.iter().enumerate() {
                    for (a, s) in acc.iter_mut().zip(&cur.rgb[(lo + i) * n..][..n]) {
                        *a = a.wrapping_add(*s as i32 * k);
                    }
                }
                for (o, a) in dst.iter_mut().zip(&acc) {
                    *o = clip8(*a);
                }
            });
            cur = Picture { w: cur.w, h, rgb: out };
        }
        cur
    }

    /// `cv2.INTER_CUBIC` on float pixels as llama.cpp's `resize_bicubic_opencv` does it: four neighbours a direction whatever the scale (no
    /// antialiasing), a = -0.75, nothing clipped. The values are 0 to 1 and a little beyond.
    pub fn resize_cv(&self, w: usize, h: usize) -> Vec<f32> {
        if (w, h) == (self.w, self.h) {
            return self.rgb.iter().map(|&b| b as f32 / 255.0).collect();
        }
        let taps = |n_in: usize, n_out: usize| -> Vec<([usize; 4], [f32; 4])> {
            let scale = n_in as f64 / n_out as f64;
            let a = -0.75f32;
            (0..n_out)
                .map(|i| {
                    let pos = ((i as f64 + 0.5) * scale - 0.5) as f32;
                    let base = pos.floor();
                    let x = pos - base;
                    let y = 1.0 - x;
                    let (w0, w1, w2) = (a * x * y * y, ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0, ((a + 2.0) * y - (a + 3.0)) * y * y + 1.0);
                    (std::array::from_fn(|j| (base as i64 + j as i64 - 1).clamp(0, n_in as i64 - 1) as usize), [w0, w1, w2, 1.0 - w0 - w1 - w2])
                })
                .collect()
        };
        let (cols, rows) = (taps(self.w, w), taps(self.h, h));
        let mut out = vec![0f32; w * h * 3];
        out.par_chunks_exact_mut(w * 3).zip(&rows).for_each(|(dst, (ys, wy))| {
            for (px, (xs, wx)) in dst.chunks_exact_mut(3).zip(&cols) {
                let mut s = [0f32; 3];
                for j in 0..4 {
                    for i in 0..4 {
                        let (src, k) = (&self.rgb[(ys[j] * self.w + xs[i]) * 3..][..3], wx[i] * wy[j]);
                        s.iter_mut().zip(src).for_each(|(s, &p)| *s += p as f32 * k);
                    }
                }
                px.iter_mut().zip(s).for_each(|(o, v)| *o = v / 255.0);
            }
        });
        out
    }
}

const PRECISION: u32 = 22;

fn clip8(v: i32) -> u8 {
    (v >> PRECISION).clamp(0, 255) as u8
}

/// The weights of one direction: for every output pixel its first input pixel and the fixed-point weights from there on.
struct Filter {
    lo: Vec<(usize, usize)>,
    k: Vec<i32>,
    size: usize,
}

impl Filter {
    fn new(n_in: usize, n_out: usize) -> Filter {
        let cubic = |x: f64| {
            let (x, a) = (x.abs(), -0.5f64);
            if x < 1.0 {
                ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
            } else if x < 2.0 {
                (((x - 5.0) * x + 8.0) * x - 4.0) * a
            } else {
                0.0
            }
        };
        let scale = n_in as f64 / n_out as f64;
        let fs = scale.max(1.0);
        let support = 2.0 * fs;
        let size = support.ceil() as usize * 2 + 1;
        let mut lo = Vec::with_capacity(n_out);
        let mut k = vec![0i32; n_out * size];
        let ss = 1.0 / fs;
        let mut w = vec![0f64; size];
        for x in 0..n_out {
            let center = (x as f64 + 0.5) * scale;
            let a = ((center - support + 0.5) as i64).max(0);
            let b = ((center + support + 0.5) as i64).min(n_in as i64);
            let n = (b - a) as usize;
            let mut sum = 0.0;
            for i in 0..n {
                w[i] = cubic(((i as i64 + a) as f64 - center + 0.5) * ss);
                sum += w[i];
            }
            for i in 0..n {
                if sum != 0.0 {
                    w[i] /= sum;
                }
                // half away from zero by an addition and a cut, not `round`
                k[x * size + i] = (w[i] * (1u32 << PRECISION) as f64 + if w[i] < 0.0 { -0.5 } else { 0.5 }) as i32;
            }
            lo.push((a as usize, n));
        }
        Filter { lo, k, size }
    }
    fn at(&self, x: usize) -> (usize, &[i32]) {
        let (lo, n) = self.lo[x];
        (lo, &self.k[x * self.size..][..n])
    }
}

/// How large a picture goes into the tower: sides are multiples of `factor` (patch x merge), the area lies between the two limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SizeRule {
    pub factor: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    /// The pixtral way instead of Qwen's: no side longer than this, then every side up to the next multiple of `factor`; resampled as OpenCV does.
    pub longest: Option<usize>,
}

impl SizeRule {
    /// `mtmd_image_preprocessor_qwen3vl::smart_resize` of llama.cpp (halves to the even side).
    pub fn fit(&self, w: usize, h: usize) -> (usize, usize) {
        if let Some(l) = self.longest {
            return self.fit_longest(w, h, l);
        }
        let (fw, fh, f) = (w as f64, h as f64, self.factor as f64);
        let mut wb = (fw / f).round_ties_even() * f;
        let mut hb = (fh / f).round_ties_even() * f;
        if wb * hb > self.max_pixels as f64 {
            let beta = (fh * fw / self.max_pixels as f64).sqrt();
            hb = (fh / beta / f).floor() * f;
            wb = (fw / beta / f).floor() * f;
        } else if wb * hb < self.min_pixels as f64 {
            let beta = (self.min_pixels as f64 / (fh * fw)).sqrt();
            hb = (fh * beta / f).ceil() * f;
            wb = (fw * beta / f).ceil() * f;
        }
        (wb.max(f) as usize, hb.max(f) as usize)
    }

    /// `mtmd_image_preprocessor_longest_edge::get_target_size` with `image_round_half_even`.
    fn fit_longest(&self, w: usize, h: usize, longest: usize) -> (usize, usize) {
        let f = self.factor;
        let ratio = w.max(h) as f64 / longest as f64;
        let within = |edge: usize| if ratio > 1.0 { ((edge as f64 / ratio).round_ties_even() as usize).max(1) } else { edge };
        let (w, h) = (within(w), within(h));
        let up = |x: f32| (x / f as f32).ceil() as usize * f;
        let down = |x: f32| ((x / f as f32).floor() as usize * f).max(f);
        // (the longest side has become the limit, so this scale is 1)
        let (mut wb, mut hb) = (up(w as f32), up(h as f32));
        let area = h as f32 * w as f32;
        if wb * hb > self.max_pixels {
            let beta = (area / self.max_pixels as f32).sqrt();
            (wb, hb) = (down(w as f32 / beta), down(h as f32 / beta));
        } else if wb * hb < self.min_pixels {
            let beta = (self.min_pixels as f32 / area).sqrt();
            (wb, hb) = (up(w as f32 * beta), up(h as f32 * beta));
        }
        if wb * hb > self.max_pixels {
            let (long, short) = if wb > hb { (&mut wb, hb) } else { (&mut hb, wb) };
            *long = (self.max_pixels / short / f * f).max(f);
        }
        (wb, hb)
    }
}

/// The values of a resized picture, colours side by side, rows from the top.
#[derive(Clone, Debug, PartialEq)]
pub enum Pixels {
    Bytes(Vec<u8>),
    /// 0 to 1 and, where the resampling overshoots, a little beyond
    Floats(Vec<f32>),
}

impl Pixels {
    /// Value `i`, 0 to 1.
    pub fn at(&self, i: usize) -> f32 {
        match self {
            Pixels::Bytes(v) => v[i] as f32 / 255.0,
            Pixels::Floats(v) => v[i],
        }
    }
    pub fn len(&self) -> usize {
        match self {
            Pixels::Bytes(v) => v.len(),
            Pixels::Floats(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// What tells these pixels from others.
    pub fn bytes(&self) -> std::borrow::Cow<'_, [u8]> {
        match self {
            Pixels::Bytes(v) => v.into(),
            Pixels::Floats(v) => v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>().into(),
        }
    }
}

/// A picture at the size the tower takes.
#[derive(Clone, Debug, PartialEq)]
pub struct Prepared {
    pub w: usize,
    pub h: usize,
    pub pixels: Pixels,
    /// the token grid: width and height in tokens
    pub nx: usize,
    pub ny: usize,
}

impl Prepared {
    pub fn new(p: &Picture, rule: SizeRule) -> Prepared {
        let (w, h) = rule.fit(p.w, p.h);
        let pixels = if rule.longest.is_some() { Pixels::Floats(p.resize_cv(w, h)) } else { Pixels::Bytes(p.resize(w, h).rgb) };
        Prepared { w, h, pixels, nx: w / rule.factor, ny: h / rule.factor }
    }
    pub fn tokens(&self) -> usize {
        self.nx * self.ny
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RULE: SizeRule = SizeRule { factor: 32, min_pixels: 8192, max_pixels: 2166784, longest: None };
    /// NemoChonk-Nano's: 1540 a side, at most 46 x 46 tokens of 28 x 28 pixels
    const LONG: SizeRule = SizeRule { factor: 28, min_pixels: 0, max_pixels: 46 * 46 * 784, longest: Some(1540) };

    #[test]
    fn sizes_as_llama_cpp_gives_them() {
        // from llama.cpp's own output for these pictures (tools/mtmd, qwen3vl_merger)
        assert_eq!(RULE.fit(150, 97), (160, 96));
        assert_eq!(RULE.fit(900, 210), (896, 224));
        assert_eq!(RULE.fit(480, 320), (480, 320));
        assert_eq!(RULE.fit(640, 488), (640, 480));
        // 488 / 32 = 15.25; 16 / 32 = 0.5 goes to the even 0, the smallest area then lifts it
        let (w, h) = RULE.fit(16, 16);
        assert!(w * h >= 8192 && w % 32 == 0 && h % 32 == 0);
        // a line: never a side of 0
        assert!(RULE.fit(20000, 3).1 >= 32);
    }

    #[test]
    fn sizes_with_a_longest_side() {
        // every side goes up to the next multiple
        assert_eq!(LONG.fit(28, 28), (28, 28));
        assert_eq!(LONG.fit(480, 320), (504, 336));
        assert_eq!(LONG.fit(29, 1), (56, 28));
        // 3000 x 1000 -> 1540 x 513.33 -> 1540 x 532
        assert_eq!(LONG.fit(3000, 1000), (1540, 532));
        // a square of 1540 has 3025 tokens; 1288 = 46 x 28
        assert_eq!(LONG.fit(2000, 2000), (1288, 1288));
        // llama.cpp's own cases (tests/test-mtmd-impl.cpp)
        assert_eq!((LONG.fit(463, 300), LONG.fit(448, 280), LONG.fit(2000, 1000)), ((476, 308), (448, 280), (1540, 784)));
        assert_eq!((LONG.fit(2000, 110).1, LONG.fit(3080, 169).1, LONG.fit(4000, 1).1), (112, 84, 28));
        for (w, h) in [(1540, 1500), (4000, 3000), (1, 9000), (1539, 1177)] {
            let (a, b) = LONG.fit(w, h);
            assert!(a % 28 == 0 && b % 28 == 0 && a > 0 && b > 0 && a * b <= LONG.max_pixels, "{w} x {h}: {a} x {b}");
        }
    }

    #[test]
    fn resampling_like_opencv() {
        let f = Picture { w: 7, h: 9, rgb: vec![200; 7 * 9 * 3] };
        assert!(f.resize_cv(33, 21).iter().all(|&v| (v - 200.0 / 255.0).abs() < 1e-6));
        let p = Picture { w: 5, h: 4, rgb: (0..60).collect() };
        assert_eq!(p.resize_cv(5, 4)[59], 59.0 / 255.0);
        // llama.cpp's own case, from cv2.resize on a checkerboard
        let board = Picture { w: 2, h: 2, rgb: [0u8, 255, 255, 0].iter().flat_map(|&v| [v, 0, 0]).collect() };
        for (x, w) in [-0.23318481f32, 0.16888428, 0.83111572, 1.23318481].iter().enumerate() {
            assert!((board.resize_cv(4, 4)[3 * x] - w).abs() < 1e-6);
        }
        // half the size: the point between two pixels, weights -3/32 19/32 19/32 -3/32
        let line = Picture { w: 8, h: 1, rgb: [0u8, 0, 100, 100, 0, 0, 0, 0].iter().flat_map(|&v| [v; 3]).collect() };
        let v = line.resize_cv(4, 1);
        let want = [(-3.0f32 / 32.0) * 100.0, (19.0 + 19.0) / 32.0 * 100.0, -3.0 / 32.0 * 100.0, 0.0];
        for (i, w) in want.iter().enumerate() {
            assert!((v[3 * i] * 255.0 - w).abs() < 1e-3, "{i}: {} {w}", v[3 * i] * 255.0);
        }
    }

    #[test]
    fn same_size_is_a_copy_and_flat_stays_flat() {
        let p = Picture { w: 5, h: 4, rgb: (0..60).collect() };
        assert_eq!(p.resize(5, 4), p);
        let f = Picture { w: 7, h: 9, rgb: vec![200; 7 * 9 * 3] };
        assert!(f.resize(33, 21).rgb.iter().all(|&v| v == 200));
        assert!(f.resize(3, 2).rgb.iter().all(|&v| v == 200));
    }

    #[test]
    fn broken_and_large_files_are_refused() {
        let l = Limits::default();
        assert!(Picture::decode(b"hello", l).is_err());
        assert!(Picture::decode(&[], l).is_err());
        let mut png = Vec::new();
        image::RgbImage::from_pixel(40, 30, image::Rgb([1, 2, 3])).write_to(&mut Cursor::new(&mut png), ImageFormat::Png).unwrap();
        assert_eq!(Picture::decode(&png, l).unwrap().rgb[..3], [1, 2, 3]);
        assert!(Picture::decode(&png[..png.len() / 2], l).is_err());
        let mut jpg = Vec::new();
        image::RgbImage::from_fn(90, 70, |x, y| image::Rgb([(x * y) as u8, x as u8, y as u8])).write_to(&mut Cursor::new(&mut jpg), ImageFormat::Jpeg).unwrap();
        assert_eq!(Picture::decode(&jpg, l).unwrap().w, 90);
        assert!(Picture::decode(&jpg[..jpg.len() * 3 / 4], l).unwrap_err().contains("breaks off"));
        assert!(Picture::decode(&png, Limits { max_pixels: 1000, ..l }).unwrap_err().contains("40 x 30"));
        assert!(Picture::decode(&png, Limits { max_bytes: 10, ..l }).is_err());
    }
}
