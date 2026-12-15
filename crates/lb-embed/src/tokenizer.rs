//! SentencePiece tokenizer (GGUF `tokenizer.ggml.model = "llama"`) built from the GGUF file itself, so no
//! tokenizer.json is needed. Must give exactly the ids llama.cpp gives for the same file
//! (tests/fixtures/spm_cases.json).
//!
//! What the file holds (embeddinggemma-300m.Q8_0.gguf): `tokenizer.ggml.tokens` (string array, 262144),
//! `tokenizer.ggml.scores` (f32 array), `tokenizer.ggml.token_type` (i32 array: 1 normal, 2 unknown, 3 control,
//! 4 user-defined, 5 unused, 6 byte), `add_bos_token` true (bos id 2), `add_eos_token` true (eos id 1),
//! `add_space_prefix` false, unknown id 3.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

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

    /// Read one value of `ty`; arrays are returned as a flat `Vec<GgufVal>`.
    fn value(&mut self, ty: u32) -> Result<GgufVal, String> {
        Ok(match ty {
            0 => GgufVal::U8(self.u8()?),
            1 => GgufVal::I8(self.u8()? as i8),
            2 => GgufVal::U16(u16::from_le_bytes([self.take(2)?[0], self.take(2)?[1]])),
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
            other => Err(format!("expected u32, got {:?}", std::mem::discriminant(other))),
        }
    }

    fn as_bool(&self) -> Result<bool, String> {
        match self {
            GgufVal::Bool(v) => Ok(*v),
            _ => Err("expected bool".into()),
        }
    }

    fn as_str_array(&self) -> Result<&[String], String> {
        match self {
            GgufVal::Arr(v) => v.iter().map(|x| match x {
                GgufVal::Str(s) => Ok(s.clone()),
                _ => Err("expected string in array".into()),
            }).collect(),
            _ => Err("expected array".into()),
        }
    }

    fn as_f32_array(&self) -> Result<Vec<f32>, String> {
        match self {
            GgufVal::Arr(v) => v.iter().map(|x| match x {
                GgufVal::F32(s) => Ok(*s),
                _ => Err("expected f32 in array".into()),
            }).collect(),
            _ => Err("expected array".into()),
        }
    }

    fn as_i32_array(&self) -> Result<Vec<i32>, String> {
        match self {
            GgufVal::Arr(v) => v.iter().map(|x| match x {
                GgufVal::I32(s) => Ok(*s),
                _ => Err("expected i32 in array".into()),
            }).collect(),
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
                "tokenizer.ggml.tokens" => tokens = Some(val.as_str_array()?.to_vec()),
                "tokenizer.ggml.scores" => scores = Some(val.as_f32_array()?),
                "tokenizer.ggml.token_type" => token_types = Some(val.as_i32_array()?),
                "tokenizer.ggml.bos_id" => bos_id = val.as_u32()?,
                "tokenizer.ggml.eos_id" => eos_id = val.as_u32()?,
                "tokenizer.ggml.unknown_token_id" => unk_id = val.as_u32()?,
                "tokenizer.ggml.add_bos_token" => add_bos = val.as_bool()?,
                "tokenizer.ggml.add_eos_token" => add_eos = val.as_bool()?,
                _ => {} // skip everything else
            }
        }

        let tokens = tokens.ok_or("missing tokenizer.ggml.tokens")?;
        let scores = scores.ok_or("missing tokenizer.ggml.scores")?;
        let token_types = token_types.ok_or("missing tokenizer.ggml.token_type")?;

        // --- build vocab map and user-defined list ---
        let mut vocab: HashMap<String, u32> = HashMap::with_capacity(tokens.len());
        for (id, tok) in tokens.iter().enumerate() {
            vocab.insert(tok.clone(), id as u32);
        }

        let mut user_defined: Vec<(String, u32)> = tokens
            .iter()
            .enumerate()
            .filter(|(id, _)| token_types.get(*id).copied().unwrap_or(0) == 4)
            .map(|(id, tok)| (tok.clone(), id as u32))
            .collect();
        // longest first; ties broken by id ascending for determinism
        user_defined.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));

        Ok(Self {
            vocab,
            scores,
            token_types,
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
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        while pos < text.len() {
            // try each user-defined token (already sorted longest-first)
            let mut matched = false;
            for (tok, id) in &self.user_defined {
                if text[pos..].starts_with(tok.as_str()) {
                    // emit the gap before this match as SPM-encoded
                    if pos > 0 && pos < text.len() {
                        // we need to track the gap start separately
                    }
                    out.extend(self.spm_encode(&text[gap_start..pos]));
                    out.push(*id);
                    pos += tok.len();
                    gap_start = pos;
                    matched = true;
                    break;
                }
            }
            if !matched {
                pos += 1; // advance one byte (we'll SPM-encode the whole gap at the end)
            }
        }
        // flush the trailing gap
        if gap_start < text.len() {
            out.extend(self.spm_encode(&text[gap_start..]));
        }

        if add_special && self.add_eos {
            out.push(self.eos_id);
        }
        out
    }

    /// SPM encode a single piece of text (no user-defined splitting, no special tokens).
    fn spm_encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }

        // replace spaces with ▁ (U+2581)
        let normalized = text.replace(' ', "\u{2581}");

        // split into UTF-8 characters as initial symbols
        let mut symbols: Vec<String> = normalized.chars().map(|c| c.to_string()).collect();

        // doubly-linked list over `symbols` (prev/next indices, usize::MAX = none)
        const NONE: usize = usize::MAX;
        let n = symbols.len();
        let mut prev: Vec<usize> = vec![NONE; n];
        let mut next: Vec<usize> = vec![NONE; n];
        for i in 0..n.saturating_sub(1) {
            prev[i + 1] = i;
            next[i] = i + 1;
        }

        // generation counter per symbol slot for stale-entry detection
        let mut gen: Vec<u64> = vec![0; n];
        let mut alive: Vec<bool> = vec![true; n];
        let mut head: Option<usize> = if n > 0 { Some(0) } else { None };
        let mut tail: Option<usize> = if n.saturating_sub(1).max(0);

        // priority queue entries: (score, left_idx, right_idx, gen_of_left)
        type Entry = MergeEntry;
        let mut pq: BinaryHeap<MergeEntry> = BinaryHeap::new();

        // helper: push the pair (a, b) into the PQ if it is in the vocabulary
        let mut push_pair = |pq: &mut BinaryHeap<MergeEntry>, a: usize, b: usize| {
            let key = format!("{}{}", symbols[a], symbols[b]);
            if let Some(&id) = self.vocab.get(key.as_str()) {
                let score = *self.scores.get(id as usize).unwrap_or(&0.0);
                pq.push(MergeEntry {
                    score,
                    left: a,
                    right: b,
                    gen: gen[a],
                });
            }
        };

        // seed the PQ with all initial adjacent pairs
        let mut cur = head;
        while let Some(i) = cur {
            if let Some(j) = next[i] {
                if j != NONE {
                    push_pair(&mut pq, i, j);
                }
            }
            cur = next[i];
        }

        // merge loop
        while let Some(entry) = pq.pop() {
            // stale check: the left symbol must still be alive and at the same generation
            if !alive[entry.left] || gen[entry.left] != entry.gen {
                continue;
            }
            // the right symbol must still be the one immediately after `left`
            if next[entry.left] != Some(entry.right) {
                return out;
            }
        }

        // collect final symbols and emit ids (byte-fallback for unknowns)
        let mut result = Vec::new();
        let mut cur = head;
        while let Some(i) = cur {
            if !alive[i] {
                cur = next[i];
                continue;
            }
            let text = &symbols[i];
            if let Some(&id) = self.vocab.get(text.as_str()) {
                result.push(id);
            } else {
                // byte-fallback: <0xHH> per UTF-8 byte
                for b in text.as_bytes() {
                    let fallback = format!("<0x{:02X}>", b);
                    if let Some(&id) = self.vocab.get(fallback.as_str()) {
                        result.push(id);
                    } else {
                        result.push(self.unk_id);
                    }
                }
            }
            cur = next[i];
        }
        result
    }
}

/// A priority-queue entry for the SPM merge loop.
struct MergeEntry {
    score: f32,
    left: usize,
    right: usize,
    gen: u64,
}

impl PartialEq for MergeEntry {
    fn eq(&self, other: &Self) -> Self {
        false
    }
}

impl Eq for MergeEntry {}

impl PartialOrd for MergeEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MergeEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // highest score first; ties broken by leftmost position first
        self.score.partial_cmp(&other.score)
            .unwrap_or(Ordering::Equal)
            .then(other.left.cmp(&self.left))
    }
}
```
