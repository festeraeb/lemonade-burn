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
}

impl SizeRule {
    /// `mtmd_image_preprocessor_qwen3vl::smart_resize` of llama.cpp (halves to the even side).
    pub fn fit(&self, w: usize, h: usize) -> (usize, usize) {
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
}

/// A picture at the size the tower takes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Prepared {
    pub pic: Picture,
    /// the token grid: width and height in tokens
    pub nx: usize,
    pub ny: usize,
}

impl Prepared {
    pub fn new(p: &Picture, rule: SizeRule) -> Prepared {
        let (w, h) = rule.fit(p.w, p.h);
        Prepared { pic: p.resize(w, h), nx: w / rule.factor, ny: h / rule.factor }
    }
    pub fn tokens(&self) -> usize {
        self.nx * self.ny
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RULE: SizeRule = SizeRule { factor: 32, min_pixels: 8192, max_pixels: 2166784 };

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
