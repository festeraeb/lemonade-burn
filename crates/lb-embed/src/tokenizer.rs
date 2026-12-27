//! SentencePiece tokenizer (GGUF `tokenizer.ggml.model = "llama"`) built from the GGUF file itself, so no
//! tokenizer.json is needed. Must give exactly the ids llama.cpp gives for the same file
//! (tests/fixtures/spm_cases.json).
//!
//! What the file holds (embeddinggemma-300m.Q8_0.gguf): `tokenizer.ggml.tokens` (string array, 262144),
//! `tokenizer.ggml.scores` (f32 array), `tokenizer.ggml.token_type` (i32 array: 1 normal, 2 unknown, 3 control,
//! 4 user-defined, 5 unused, 6 byte), `add_bos_token` true (bos id 2), `add_eos_token` true (eos id 1),
//! `add_space_prefix` false, unknown id 3.
use std::cmp::Ordering;
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// GGUF metadata reader (little-endian, stops before the tensor data)
// ---------------------------------------------------------------------------

struct GgufReader<'a> {
    d: &'a [u8],
    p: usize,
}

impl<'a> GgufReader<'a> {
    fn new(d: &'a [u8]) -> Self {
        Self { d, p: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.p + n > self.d.len() {
            return Err(format!("unexpected end of file at byte {}", self.p));
        }
        let s = &self.d[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn i32(&mut self) -> Result<i32, String> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }

    fn f32(&mut self) -> Result<f32, String> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn string(&mut self) -> Result<String, String> {
        let n = self.u64()? as usize;
        let b = self.take(n)?;
        String::from_utf8(b.to_vec()).map_err(|e| format!("bad utf8 in key: {}", e))
    }

    /// Read one value of `ty`; arrays come back as a flat `Vec<GgufVal>`.
    fn value(&mut self, ty: u32) -> Result<GgufVal, String> {
        Ok(match ty {
            0 => GgufVal::U8(self.u8()?),
            1 => GgufVal::I8(self.u8()? as i8),
            2 => {
                let b = self.take(2)?;
                GgufVal::U16(u16::from_le_bytes([b[0], b[1]]))
            }
            3 => {
                let b = self.take(2)?;
                GgufVal::I16(i16::from_le_bytes([b[0], b[1]]))
            }
            4 => GgufVal::U32(self.u32()?),
            5 => GgufVal::I32(self.i32()?),
            6 => GgufVal::F32(self.f32()?),
            7 => GgufVal::Bool(self.u8()? != 0),
            8 => GgufVal::Str(self.string()?),
            9 => {
                let elem = self.u32()?;
                let n = self.u64()? as usize;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.value(elem)?);
                }
                GgufVal::Arr(v)
            }
            10 => GgufVal::U64(self.u64()?),
            11 => {
                let b = self.take(8)?;
                GgufVal::I64(i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
            }
            12 => {
                let b = self.take(8)?;
                GgufVal::F64(f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
            }
            other => return Err(format!("unknown gguf value type {}", other)),
        })
    }
}

enum GgufVal {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Arr(Vec<GgufVal>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufVal {
    fn as_u32(&self) -> Result<u32, String> {
        match self {
            GgufVal::U32(v) => Ok(*v),
            _ => Err("expected u32".into()),
        }
    }

    fn as_bool(&self) -> Result<bool, String> {
        match self {
            GgufVal::Bool(v) => Ok(*v),
            _ => Err("expected bool".into()),
        }
    }

    fn as_str_array(&self) -> Result<Vec<String>, String> {
        match self {
            GgufVal::Arr(v) => v
                .iter()
                .map(|x| match x {
                    GgufVal::Str(s) => Ok(s.clone()),
                    _ => Err("expected string in array".into()),
                })
                .collect(),
            _ => Err("expected array".into()),
        }
    }

    fn as_f32_array(&self) -> Result<Vec<f32>, String> {
        match self {
            GgufVal::Arr(v) => v
                .iter()
                .map(|x| match x {
                    GgufVal::F32(s) => Ok(*s),
                    _ => Err("expected f32 in array".into()),
                })
                .collect(),
            _ => Err("expected array".into()),
        }
    }

    fn as_i32_array(&self) -> Result<Vec<i32>, String> {
        match self {
            GgufVal::Arr(v) => v
                .iter()
                .map(|x| match x {
                    GgufVal::I32(s) => Ok(*s),
                    _ => Err("expected i32 in array".into()),
                })
                .collect(),
            _ => Err("expected array".into()),
        }
    }
}

// ---------------------------------------------------------------------------
// SpmTokenizer
// ---------------------------------------------------------------------------

pub struct SpmTokenizer {
    /// token text -> id
    vocab: HashMap<String, u32>,
    /// score indexed by id
    scores: Vec<f32>,
    /// token_type indexed by id
    token_types: Vec<i32>,
    /// user-defined tokens (type 4), sorted longest-first for greedy matching
    user_defined: Vec<(String, u32)>,
    /// the same, grouped by first character (each group still longest-first), so a position checks only a few
    special_by_first: HashMap<char, Vec<(String, u32)>>,
    bos_id: u32,
    eos_id: u32,
    unk_id: u32,
    add_bos: bool,
    add_eos: bool,
}

impl SpmTokenizer {
    /// Read the vocabulary from a GGUF file's metadata (the tensors are not read).
    pub fn from_gguf(path: &str) -> Result<SpmTokenizer, String> {
        let data = std::fs::read(path).map_err(|e| format!("cannot read {}: {}", path, e))?;
        let mut r = GgufReader::new(&data);

        // --- header ---
        let magic = r.take(4)?;
        if magic != b"GGUF" {
            return Err("not a GGUF file".into());
        }
        let _version = r.u32()?;
        let _tensor_count = r.u64()?;
        let kv_count = r.u64()? as usize;

        // --- key-value pairs (we stop here; tensors are never read) ---
        let mut tokens: Option<Vec<String>> = None;
        let mut scores: Option<Vec<f32>> = None;
        let mut token_types: Option<Vec<i32>> = None;
        let mut bos_id = 0u32;
        let mut eos_id = 0u32;
        let mut unk_id = 0u32;
        let mut add_bos = false;
        let mut add_eos = false;

        for _ in 0..kv_count {
            let key = r.string()?;
            let ty = r.u32()?;
            let val = r.value(ty)?;
            match key.as_str() {
                "tokenizer.ggml.tokens" => tokens = Some(val.as_str_array()?),
                "tokenizer.ggml.scores" => scores = Some(val.as_f32_array()?),
                "tokenizer.ggml.token_type" => token_types = Some(val.as_i32_array()?),
                "tokenizer.ggml.bos_token_id" => bos_id = val.as_u32()?,
                "tokenizer.ggml.eos_token_id" => eos_id = val.as_u32()?,
                "tokenizer.ggml.unknown_token_id" => unk_id = val.as_u32()?,
                "tokenizer.ggml.add_bos_token" => add_bos = val.as_bool()?,
                "tokenizer.ggml.add_eos_token" => add_eos = val.as_bool()?,
                _ => {} // skip everything else
            }
        }

        let tokens = tokens.ok_or("missing tokenizer.ggml.tokens")?;
        let scores = scores.unwrap_or_else(|| vec![0.0; tokens.len()]);
        let token_types = token_types.unwrap_or_else(|| vec![1; tokens.len()]);

        // --- build vocab map and user-defined list ---
        let mut vocab: HashMap<String, u32> = HashMap::with_capacity(tokens.len());
        for (id, tok) in tokens.iter().enumerate() {
            vocab.insert(tok.clone(), id as u32);
        }

        let mut user_defined: Vec<(String, u32)> = tokens
            .iter()
            .enumerate()
            .filter(|(id, _)| token_types.get(*id).copied().map_or(false, |t| t == 4 || t == 3))
            .map(|(id, tok)| (tok.clone(), id as u32))
            .collect();
        // longest first; ties broken by id ascending for determinism
        user_defined.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));

        Ok(Self {
            vocab,
            scores,
            token_types,
            special_by_first: {
                let mut m: HashMap<char, Vec<(String, u32)>> = HashMap::new();
                for (t, id) in &user_defined {
                    if let Some(c) = t.chars().next() {
                        m.entry(c).or_default().push((t.clone(), *id));
                    }
                }
                m
            },
            user_defined,
            bos_id,
            eos_id,
            unk_id,
            add_bos,
            add_eos,
        })
    }

    /// Token ids for `text`; with `add_special`, bos first and eos last (as the file says).
    pub fn encode(&self, text: &str, add_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_special && self.add_bos {
            out.push(self.bos_id);
        }

        // --- split on user-defined tokens (longest match, left to right) ---
        let mut gap_start = 0usize;
        let mut pos = 0usize;
        while pos < text.len() {
            // user_defined is sorted longest-first, so the first hit is the longest match
            let first = text[pos..].chars().next().unwrap();
            if let Some((tok, id)) = self
                .special_by_first
                .get(&first)
                .and_then(|cands| cands.iter().find(|(tok, _)| text[pos..].starts_with(tok.as_str())))
            {
                out.extend(self.spm_encode(&text[gap_start..pos]));
                out.push(*id);
                pos += tok.len();
                gap_start = pos;
            } else {
                // step one whole char so we never cut a multi-byte char in half
                let c = text[pos..].chars().next().unwrap();
                pos += c.len_utf8();
            }
        }
        if gap_start < text.len() {
            out.extend(self.spm_encode(&text[gap_start..]));
        }

        if add_special && self.add_eos {
            out.push(self.eos_id);
        }
        out
    }

    /// SPM encode one piece (no user-defined splitting, no special tokens), as llama.cpp's SPM tokenizer does:
    /// spaces become U+2581; one symbol per character; repeatedly merge the adjacent pair whose joined text is in the
    /// vocabulary with the highest score (ties: leftmost); then each symbol is its id, or its bytes as <0xXX> tokens.
    fn spm_encode(&self, text: &str) -> Vec<u32> {
        use std::collections::BinaryHeap;
        if text.is_empty() {
            return Vec::new();
        }
        let norm = text.replace(' ', "\u{2581}");
        // symbols as byte ranges [start, end) into `norm`, in a doubly linked list over the initial positions
        let mut span: Vec<(usize, usize)> = norm.char_indices().map(|(i, c)| (i, i + c.len_utf8())).collect();
        let n = span.len();
        let mut prev: Vec<isize> = (0..n as isize).map(|i| i - 1).collect();
        let mut next: Vec<isize> = (0..n as isize).map(|i| if i + 1 < n as isize { i + 1 } else { -1 }).collect();
        let mut alive = vec![true; n];
        let mut heap: BinaryHeap<Bigram> = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<Bigram>, span: &[(usize, usize)], l: isize, r: isize| {
            if l < 0 || r < 0 {
                return;
            }
            let (l, r) = (l as usize, r as usize);
            if let Some(&id) = self.vocab.get(&norm[span[l].0..span[r].1]) {
                heap.push(Bigram { score: self.scores[id as usize], left: l, right: r, len: span[r].1 - span[l].0 });
            }
        };
        for i in 1..n {
            push(&mut heap, &span, i as isize - 1, i as isize);
        }
        while let Some(b) = heap.pop() {
            let (l, r) = (b.left, b.right);
            // stale: a side was merged away, they are no longer neighbours, or the left one has grown since
            if !alive[l] || !alive[r] || next[l] != r as isize || span[r].1 - span[l].0 != b.len {
                continue;
            }
            span[l].1 = span[r].1;
            alive[r] = false;
            next[l] = next[r];
            if next[r] >= 0 {
                prev[next[r] as usize] = l as isize;
            }
            push(&mut heap, &span, prev[l], l as isize);
            push(&mut heap, &span, l as isize, next[l]);
        }
        let mut out = Vec::new();
        let mut cur: isize = 0;
        while cur >= 0 {
            let c = cur as usize;
            let piece = &norm[span[c].0..span[c].1];
            match self.vocab.get(piece) {
                Some(&id) => out.push(id),
                None => {
                    for b in piece.as_bytes() {
                        out.push(*self.vocab.get(format!("<0x{b:02X}>").as_str()).unwrap_or(&self.unk_id));
                    }
                }
            }
            cur = next[c];
        }
        out
    }
}

/// A candidate merge: higher score first, then the leftmost.
struct Bigram {
    score: f32,
    left: usize,
    right: usize,
    len: usize,
}

impl PartialEq for Bigram {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == std::cmp::Ordering::Equal
    }
}
impl Eq for Bigram {}
impl PartialOrd for Bigram {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Bigram {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.score.total_cmp(&o.score).then_with(|| o.left.cmp(&self.left))
    }
}

