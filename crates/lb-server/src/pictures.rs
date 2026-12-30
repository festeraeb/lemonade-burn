//! Pictures in chat requests: OpenAI `image_url` parts with a `data:` URL (PNG or JPEG in base64). Nothing is ever fetched.
//!
//! The way of a picture: the chat route takes it out of the message, decodes and resizes it ([`Eyes::take`]) and puts its cells where the
//! chat template wrote the picture token ([`place`]); the model thread runs the picture part for those the kept state does not cover
//! ([`Look::see`]) and then reads the prompt. A server started without `--mmproj` answers 400.

use serde_json::Value;
use std::sync::Arc;

/// What turns picture files into cells of a prompt: the picture part of the loaded model.
pub trait Eyes: Send + Sync {
    /// The token the chat template writes for a picture.
    fn pad(&self) -> u32;
    /// Decodes and resizes a file, on a thread of the HTTP side. The error is the client's (400).
    fn take(&self, file: &[u8]) -> Result<Arc<dyn Look>, String>;
    /// The largest file, in bytes.
    fn max_bytes(&self) -> usize;
    /// The most pictures in one request.
    fn most(&self) -> usize;
}

/// A picture of a request.
pub trait Look: Send + Sync {
    /// The ids of its cells.
    fn ids(&self) -> Vec<u32>;
    /// Makes its vectors, if they are not there yet. Called on the model thread.
    fn see(&self) -> Result<(), String>;
}

/// A picture and the cell of the prompt after its last one.
pub type Placed = (usize, Arc<dyn Look>);

/// The `data:` URLs of the pictures of `messages`, in order. An error is what the client is told.
pub fn urls(messages: &[Value]) -> Result<Vec<&str>, String> {
    let mut out = Vec::new();
    let mut other = None;
    for p in messages.iter().filter_map(|m| m.get("content").and_then(Value::as_array)).flatten() {
        let kind = p.get("type").and_then(Value::as_str).unwrap_or("");
        let picture = matches!(kind, "image_url" | "image");
        if !picture && p.get("image_url").is_none() {
            if matches!(kind, "video" | "video_url" | "audio" | "audio_url" | "input_audio") {
                other = Some(kind);
            }
            continue;
        }
        let u = p.get("image_url").filter(|_| picture);
        let u = u.and_then(|u| u.get("url")).or(u).and_then(Value::as_str);
        out.push(u.ok_or("a picture is sent as {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/png;base64,...\"}}")?);
    }
    match other {
        Some(k) if !out.is_empty() => Err(format!("a part of type {k} beside a picture: only text and pictures are read")),
        _ => Ok(out),
    }
}

/// The file in a `data:` URL.
pub fn file_of(url: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
    use base64::engine::{general_purpose::GeneralPurpose, DecodePaddingMode, GeneralPurposeConfig};
    use base64::Engine;
    let is = |p: &str| url.get(..p.len()).is_some_and(|s| s.eq_ignore_ascii_case(p));
    if !is("data:") {
        return Err("pictures are taken from data: URLs only (data:image/png;base64,...); this server does not fetch addresses".into());
    }
    let (head, body) = url[5..].split_once(',').ok_or("the data: URL of a picture has no comma")?;
    if !head.to_ascii_lowercase().ends_with(";base64") {
        return Err("the data: URL of a picture must be base64 (data:image/png;base64,...)".into());
    }
    if body.len() / 4 * 3 > max_bytes + 3 {
        return Err(format!("a picture of about {} bytes; at most {max_bytes} are taken", body.len() / 4 * 3));
    }
    let clean: std::borrow::Cow<str> = if body.bytes().any(|b| b.is_ascii_whitespace()) { body.split_ascii_whitespace().collect::<String>().into() } else { body.into() };
    const ANY: GeneralPurpose = GeneralPurpose::new(&base64::alphabet::STANDARD, GeneralPurposeConfig::new().with_decode_padding_mode(DecodePaddingMode::Indifferent));
    ANY.decode(clean.as_bytes()).map_err(|e| format!("the base64 of a picture is broken: {e}"))
}

/// Every picture token of the prompt becomes the cells of its picture.
pub fn place(prompt: &[u32], pad: u32, looks: Vec<Arc<dyn Look>>) -> Result<(Vec<u32>, Vec<Placed>), String> {
    let n = prompt.iter().filter(|&&t| t == pad).count();
    if n != looks.len() {
        return Err(format!("{} pictures were sent and the prompt has {n} places for them (the text of a message must not contain the picture token)", looks.len()));
    }
    let (mut ids, mut placed) = (Vec::with_capacity(prompt.len()), Vec::with_capacity(n));
    let mut looks = looks.into_iter();
    for &t in prompt {
        if t == pad {
            let l = looks.next().unwrap();
            ids.extend(l.ids());
            placed.push((ids.len(), l));
        } else {
            ids.push(t);
        }
    }
    Ok((ids, placed))
}

/// Pictures of the Qwen 4 family: `lb_vision`'s tower and the book of pictures of `lb_qwen4`.
#[cfg(feature = "qwen4")]
pub mod qwen {
    use super::{Arc, Eyes, Look};
    use burn::tensor::Device;
    use lb_qwen4::pics::{Book, Pic, MAX_CELLS};
    use lb_vision::{Limits, Picture, Prepared, SizeRule, Tower, TowerOpts};
    use sha2::{Digest, Sha256};
    use std::io::{Read, Seek, SeekFrom};
    use std::path::Path;
    use std::sync::Mutex;
    use std::time::Instant;

    fn knob(name: &str) -> Option<usize> {
        let v = std::env::var(name).ok()?;
        let n = v.trim().parse().ok();
        if n.is_none() {
            eprintln!("lb-server: {name}={v} is not a number, not used");
        }
        n
    }

    /// Where the picture part runs: `LB_VISION_CUDA_DEVICE=N`, or `cpu`; without it on the model's card (`LB_CUDA_DEVICE`) when the model
    /// is on one, else on the processors.
    ///
    /// The second value: it is a card the model runs on.
    fn device(gpu: bool) -> Result<(Device, bool), String> {
        let said = std::env::var("LB_VISION_CUDA_DEVICE").ok();
        #[cfg(feature = "qwen4-cuda")]
        {
            let n = match said.as_deref().map(str::trim) {
                Some("cpu") => None,
                Some(v) => Some(v.parse::<usize>().map_err(|_| format!("LB_VISION_CUDA_DEVICE={v}: a card number or \"cpu\""))?),
                None => gpu.then(|| knob("LB_CUDA_DEVICE").unwrap_or(0)),
            };
            // several cards for the model: any of them may be meant
            let several = std::env::var_os("LB_Q4_CARDS").is_some();
            let shared = gpu && n.is_some_and(|n| several || n == knob("LB_CUDA_DEVICE").unwrap_or(0));
            Ok((n.map_or_else(Device::flex, Device::cuda), shared))
        }
        #[cfg(not(feature = "qwen4-cuda"))]
        {
            let _ = gpu;
            match said.as_deref() {
                None | Some("cpu") => Ok((Device::flex(), false)),
                Some(_) => Err("LB_VISION_CUDA_DEVICE: this build has no CUDA; the picture part runs on the processors".into()),
            }
        }
    }

    /// The picture part, opened before the language model fills the card.
    pub struct Part {
        tower: Tower,
        /// it is on a card the model runs on
        shared: bool,
        /// goes into the name of every picture: another picture part gives other vectors
        name: [u8; 32],
    }

    /// A hash of the file's size and of 64 pieces spread over it (fine-tunes share header and size).
    fn name_of(path: &Path) -> std::io::Result<[u8; 32]> {
        let mut f = std::fs::File::open(path)?;
        let len = f.metadata()?.len();
        let mut h = Sha256::new();
        h.update(len.to_le_bytes());
        for i in 0..64 {
            f.seek(SeekFrom::Start(len / 64 * i))?;
            let mut b = Vec::new();
            (&mut f).take(64 << 10).read_to_end(&mut b)?;
            h.update(&b);
        }
        Ok(h.finalize().into())
    }

    impl Part {
        pub fn open(path: &Path, gpu: bool) -> Result<Part, String> {
            let t0 = Instant::now();
            // a block of weights at a time from the file (LB_VISION_KEEP=0), or all of them on the device
            let keep = std::env::var("LB_VISION_KEEP").map_or(true, |v| v != "0");
            let opts = TowerOpts {
                keep,
                score_bytes: knob("LB_VISION_SCORE_MB").map_or(TowerOpts::default().score_bytes, |m| m.max(1) << 20),
                min_pixels: knob("LB_VISION_MIN_PIXELS"),
                max_pixels: knob("LB_VISION_MAX_PIXELS"),
                ..Default::default()
            };
            let (dev, shared) = device(gpu)?;
            let tower = Tower::open(path, dev, opts)?;
            let r = tower.rule();
            let most = r.max_pixels / (r.factor * r.factor);
            if most > MAX_CELLS || r.min_pixels > r.max_pixels {
                return Err(format!("pictures of {} to {} pixels are not possible (at most {MAX_CELLS} tokens)", r.min_pixels, r.max_pixels));
            }
            eprintln!(
                "lb-server: picture part {} on {:?}, weights {} MB {}, up to {most} tokens a picture, {:.1} s",
                path.file_name().unwrap_or_default().to_string_lossy(),
                tower.device(),
                tower.weight_bytes() >> 20,
                if keep { "kept there" } else { "from the file for every picture" },
                t0.elapsed().as_secs_f64()
            );
            Ok(Part { name: name_of(path).map_err(|e| format!("{}: {e}", path.display()))?, tower, shared })
        }

        /// Card memory the model must leave free for the work on a picture.
        pub fn room(&self) -> usize {
            if self.shared { self.tower.work_bytes() } else { 0 }
        }

        pub fn width(&self) -> usize {
            self.tower.out_dim
        }

        /// The picture part of a loaded model.
        pub fn eyes(self, book: Arc<Book>, pad: u32) -> Arc<dyn Eyes> {
            let lim = Limits::default();
            let lim = Limits { max_bytes: knob("LB_VISION_MAX_MB").map_or(lim.max_bytes, |m| m << 20), ..lim };
            Arc::new(QwenEyes { rule: self.tower.rule(), pad, lim, name: self.name, one: Mutex::new(()), book, part: Arc::new(Mutex::new(self)) })
        }
    }

    struct QwenEyes {
        rule: SizeRule,
        pad: u32,
        lim: Limits,
        name: [u8; 32],
        /// one file is decoded at a time: a large one takes some hundred MB
        one: Mutex<()>,
        book: Arc<Book>,
        part: Arc<Mutex<Part>>,
    }

    struct Seen {
        pic: Arc<Pic>,
        pixels: Mutex<Option<Prepared>>,
        book: Arc<Book>,
        part: Arc<Mutex<Part>>,
    }

    impl Eyes for QwenEyes {
        fn pad(&self) -> u32 {
            self.pad
        }
        fn max_bytes(&self) -> usize {
            self.lim.max_bytes
        }
        fn most(&self) -> usize {
            lb_qwen4::pics::RECENT
        }
        fn take(&self, file: &[u8]) -> Result<Arc<dyn Look>, String> {
            let p = {
                let _one = self.one.lock().unwrap_or_else(|e| e.into_inner());
                Prepared::new(&Picture::decode(file, self.lim)?, self.rule)
            };
            let mut h = Sha256::new();
            h.update(self.name);
            h.update((p.nx as u64).to_le_bytes());
            h.update((p.ny as u64).to_le_bytes());
            h.update(&p.pic.rgb);
            let pic = self.book.add(&h.finalize(), p.nx, p.ny)?;
            Ok(Arc::new(Seen { pic, pixels: Mutex::new(Some(p)), book: self.book.clone(), part: self.part.clone() }))
        }
    }

    impl Look for Seen {
        fn ids(&self) -> Vec<u32> {
            self.pic.ids().collect()
        }
        fn see(&self) -> Result<(), String> {
            // others may have pushed it out while this request waited
            self.book.hold(&self.pic);
            if self.pic.emb().is_some() {
                return Ok(());
            }
            let Some(p) = self.pixels.lock().unwrap_or_else(|e| e.into_inner()).take() else { return Err("the picture was read before and failed".into()) };
            let part = self.part.lock().unwrap_or_else(|e| e.into_inner());
            let t0 = Instant::now();
            let v = part.tower.embed(&p)?;
            // the model may need the room before the next picture comes
            part.tower.release();
            eprintln!("lb-server: a picture of {} x {} ({} x {} tokens) went through the picture part in {:.2} s", p.pic.w, p.pic.h, p.nx, p.ny, t0.elapsed().as_secs_f64());
            self.pic.set_emb(v);
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    struct Two;
    impl Look for Two {
        fn ids(&self) -> Vec<u32> {
            vec![1 << 31, 1 << 31 | 1]
        }
        fn see(&self) -> Result<(), String> {
            Ok(())
        }
    }

    #[test]
    fn urls_of_a_conversation() {
        let m = [
            json!({"role": "system", "content": "s"}),
            json!({"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "image_url", "image_url": {"url": "data:1", "detail": "low"}}, {"type": "image_url", "image_url": "data:2"}]}),
            json!({"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:3"}}]}),
        ];
        assert_eq!(urls(&m).unwrap(), ["data:1", "data:2", "data:3"]);
        assert!(urls(&[json!({"content": [{"type": "text", "text": "a"}]})]).unwrap().is_empty());
        assert!(urls(&[json!({"content": [{"type": "image", "image": "x"}]})]).is_err());
        assert!(urls(&[json!({"content": [{"image_url": "data:1"}]})]).is_err());
        // a video part alone is what it always was (not read); beside a picture it is refused
        assert!(urls(&[json!({"content": [{"type": "video", "video": "x"}]})]).unwrap().is_empty());
        assert!(urls(&[json!({"content": [{"type": "video", "video": "x"}, {"type": "image_url", "image_url": "data:1"}]})]).is_err());
    }

    #[test]
    fn files_of_data_urls() {
        assert_eq!(file_of("data:image/png;base64,aGFsbG8=", 100).unwrap(), b"hallo");
        assert_eq!(file_of("DATA:image/png;charset=x;BASE64,aGFs\nbG8", 100).unwrap(), b"hallo");
        for bad in ["http://a/b.png", "https://a/b.png", "file:///etc/passwd", "data:image/png;base64", "data:image/png,abc", "data:image/png;base64,a*b", "dätä"] {
            assert!(file_of(bad, 100).is_err(), "{bad}");
        }
        assert!(file_of("data:image/png;base64,aGFsbG8gaGFsbG8gaGFsbG8=", 10).unwrap_err().contains("at most 10"));
    }

    #[test]
    fn cells_take_the_place_of_the_token() {
        let two = || Arc::new(Two) as Arc<dyn Look>;
        let (ids, at) = place(&[5, 9, 6, 9], 9, vec![two(), two()]).unwrap();
        assert_eq!(ids, [5, 1 << 31, 1 << 31 | 1, 6, 1 << 31, 1 << 31 | 1]);
        assert_eq!(at.iter().map(|a| a.0).collect::<Vec<_>>(), [3, 6]);
        assert!(place(&[5, 9, 6, 9], 9, vec![two()]).is_err() && place(&[5], 9, vec![two()]).is_err());
    }
}
