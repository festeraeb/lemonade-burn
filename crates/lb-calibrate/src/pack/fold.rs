//! Routing scrapes -> compact per-model files. A record keeps the picks and nothing else of a request: no prompt
//! text and no token ids, so a folded file is a few hundred bytes a token.

use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

pub const MAGIC: &[u8; 8] = b"LBROUTE1";
/// No pick recorded for this (token, layer, rank).
pub const NONE: u16 = u16::MAX;
pub const NO_TOPIC: u8 = u8::MAX;

/// One scrape: a prompt batch (`prefill`) or a generated token (`decode`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Rec {
    /// Server start or write time and running number from the request id: the time order of the records.
    pub epoch: u64,
    pub seq: u32,
    pub decode: bool,
    /// Index into [`TopicTable`]; `NO_TOPIC` when the prompt kind was not recorded.
    pub topic: u8,
    pub n_tok: u32,
    pub n_layer: u16,
    pub k: u8,
    /// `[token][layer][rank]`, `NONE` where nothing was recorded.
    pub rows: Vec<u16>,
}

impl Rec {
    pub fn row(&self, tok: usize, layer: usize) -> &[u16] {
        let (l, k) = (self.n_layer as usize, self.k as usize);
        let o = (tok * l + layer) * k;
        &self.rows[o..o + k]
    }
}

/// Prompt kinds by request id, from a two-column TSV (`request_id<TAB>topic`). Topic numbers are alphabetical, so
/// every fold with the same table numbers them the same way.
#[derive(Clone, Debug, Default)]
pub struct TopicTable {
    pub names: Vec<String>,
    of: HashMap<String, u8>,
}

impl TopicTable {
    pub fn read(p: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(p).with_context(|| p.display().to_string())?;
        let pairs: Vec<(&str, &str)> = text.lines().filter_map(|l| l.split_once('\t')).collect();
        let names: Vec<String> = pairs.iter().map(|(_, t)| t.to_string()).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
        if names.len() >= NO_TOPIC as usize {
            bail!("{}: {} topics, at most 254", p.display(), names.len());
        }
        let ix: HashMap<&str, u8> = names.iter().enumerate().map(|(i, n)| (n.as_str(), i as u8)).collect();
        let of = pairs.iter().map(|(r, t)| (r.to_string(), ix[t])).collect();
        Ok(Self { names, of })
    }
}

#[derive(Deserialize)]
struct RawAct {
    layer: usize,
    #[serde(default)]
    token_pos: usize,
    #[serde(default)]
    expert_ids: Vec<u32>,
}

#[derive(Deserialize)]
struct Raw {
    model_id: String,
    #[serde(default)]
    request_id: String,
    #[serde(default)]
    phase: String,
    #[serde(default)]
    n_tokens: usize,
    activations: Vec<RawAct>,
}

/// `nb-server-<epoch>-<n>` (or any id whose last two number groups are those) -> (epoch, n).
pub fn time_of(request_id: &str) -> Option<(u64, u32)> {
    let nums: Vec<&str> = request_id.split(|c: char| !c.is_ascii_digit()).filter(|s| !s.is_empty()).collect();
    let i = nums.iter().position(|s| s.len() == 10 || s.len() == 13)?;
    let t: u64 = nums[i].parse().ok()?;
    let t = if nums[i].len() == 13 { t / 1000 } else { t };
    Some((t, nums.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(0)))
}

fn to_rec(r: &Raw, topics: &TopicTable) -> Option<Rec> {
    let k = r.activations.iter().map(|a| a.expert_ids.len()).max()?;
    let n_layer = r.activations.iter().map(|a| a.layer).max()? + 1;
    // The tokens of a record are the positions it has picks for. A recording that continues a kept context numbers its
    // positions from the start of that context (lemonade-burn does), so the highest position is not the number of tokens.
    let mut positions: Vec<usize> = r.activations.iter().map(|a| a.token_pos).collect();
    positions.sort_unstable();
    positions.dedup();
    let n_tok = positions.len();
    if k == 0 || k > 64 || n_layer > 512 || n_tok == 0 || n_tok > 1 << 20 {
        return None;
    }
    let mut rows = vec![NONE; n_tok * n_layer * k];
    for a in &r.activations {
        let t = positions.binary_search(&a.token_pos).ok()?;
        for (j, &e) in a.expert_ids.iter().enumerate() {
            rows[(t * n_layer + a.layer) * k + j] = u16::try_from(e).ok()?;
        }
    }
    let (epoch, seq) = time_of(&r.request_id).unwrap_or((0, 0));
    let decode = if r.phase.is_empty() { r.n_tokens <= 1 && n_tok == 1 } else { r.phase == "decode" };
    let topic = topics.of.get(&r.request_id).copied().unwrap_or(NO_TOPIC);
    Some(Rec { epoch, seq, decode, topic, n_tok: n_tok as u32, n_layer: n_layer as u16, k: k as u8, rows })
}

pub fn write_rec(w: &mut impl Write, r: &Rec) -> std::io::Result<()> {
    w.write_all(&r.epoch.to_le_bytes())?;
    w.write_all(&r.seq.to_le_bytes())?;
    w.write_all(&[r.decode as u8, r.topic, r.k, 0])?;
    w.write_all(&r.n_tok.to_le_bytes())?;
    w.write_all(&(r.n_layer as u32).to_le_bytes())?;
    let mut b = Vec::with_capacity(r.rows.len() * 2);
    r.rows.iter().for_each(|x| b.extend(x.to_le_bytes()));
    w.write_all(&b)
}

pub fn read_file(p: &Path) -> Result<Vec<Rec>> {
    let b = std::fs::read(p).with_context(|| p.display().to_string())?;
    if b.len() < 8 || &b[..8] != MAGIC {
        bail!("{}: not a folded routing file", p.display());
    }
    let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let (mut o, mut out) = (8, Vec::new());
    while o < b.len() {
        if o + 24 > b.len() {
            bail!("{}: cut short at byte {o}", p.display());
        }
        let (n_tok, n_layer, k) = (u32_at(o + 16), u32_at(o + 20) as u16, b[o + 14]);
        let n = n_tok as usize * n_layer as usize * k as usize;
        let end = o + 24 + n * 2;
        if end > b.len() {
            bail!("{}: cut short at byte {o}", p.display());
        }
        out.push(Rec {
            epoch: u64::from_le_bytes(b[o..o + 8].try_into().unwrap()),
            seq: u32_at(o + 8),
            decode: b[o + 12] != 0,
            topic: b[o + 13],
            n_tok,
            n_layer,
            k,
            rows: b[o + 24..end].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect(),
        });
        o = end;
    }
    Ok(out)
}

/// Every `*.lbr` of a folder, in time order.
pub fn read_dir(dir: &Path) -> Result<Vec<Rec>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir).with_context(|| dir.display().to_string())?.filter_map(|e| Some(e.ok()?.path())).filter(|p| p.extension().is_some_and(|x| x == "lbr")).collect();
    files.sort();
    if files.is_empty() {
        bail!("{}: no .lbr files", dir.display());
    }
    let parts: Vec<Vec<Rec>> = files.par_iter().map(|p| read_file(p)).collect::<Result<_>>()?;
    let mut out: Vec<Rec> = parts.into_iter().flatten().collect();
    out.sort_by_key(|r| (r.epoch, r.seq));
    Ok(out)
}

/// The regular files of a tar stream (ustar / GNU; long-name and pax records are skipped, names are not needed).
pub fn tar_files(mut r: impl Read, mut f: impl FnMut(Vec<u8>) -> Result<()>) -> Result<()> {
    let mut h = [0u8; 512];
    loop {
        match r.read_exact(&mut h) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(()),
            Err(e) => return Err(e.into()),
        }
        if h.iter().all(|&b| b == 0) {
            continue; // end-of-archive blocks, or padding between appended archives
        }
        let raw = &h[124..136];
        let size = if raw[0] & 0x80 != 0 {
            raw[1..].iter().fold(0u64, |a, &b| a << 8 | b as u64)
        } else {
            raw.iter().filter(|b| (b'0'..=b'7').contains(b)).fold(0u64, |a, &b| a * 8 + (b - b'0') as u64)
        };
        let mut body = Vec::with_capacity(size as usize);
        if r.by_ref().take(size).read_to_end(&mut body)? as u64 != size {
            bail!("tar stream cut short inside a file of {size} bytes");
        }
        std::io::copy(&mut r.by_ref().take(size.next_multiple_of(512) - size), &mut std::io::sink())?;
        if matches!(h[156], b'0' | 0) && size > 0 {
            f(body)?;
        }
    }
}

/// Counts of one fold run, per model.
#[derive(Debug, Default)]
pub struct Tally {
    pub records: BTreeMap<String, (u64, u64)>,
    pub unreadable: u64,
    pub other_models: u64,
}

/// Folds scrape files into `OUT/<model>/<tag>.lbr`. Files arrive in batches so parsing uses all threads.
pub struct Folder {
    out: PathBuf,
    tag: String,
    only: Vec<String>,
    topics: TopicTable,
    files: HashMap<String, BufWriter<std::fs::File>>,
    batch: Vec<Vec<u8>>,
    batch_bytes: usize,
    pub tally: Tally,
}

impl Folder {
    pub fn new(out: &Path, tag: &str, only: Vec<String>, topics: TopicTable) -> Self {
        Self { out: out.into(), tag: tag.into(), only, topics, files: HashMap::new(), batch: Vec::new(), batch_bytes: 0, tally: Tally::default() }
    }

    pub fn push(&mut self, body: Vec<u8>) -> Result<()> {
        self.batch_bytes += body.len();
        self.batch.push(body);
        if self.batch_bytes > 256 << 20 || self.batch.len() >= 20_000 {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        self.batch_bytes = 0;
        let batch = std::mem::take(&mut self.batch);
        let (only, topics) = (&self.only, &self.topics);
        // one file may hold several scrapes one behind the other; a broken one ends its own file only
        type Parsed = (Vec<(String, Rec)>, u64, u64);
        let parsed: Vec<Parsed> = batch
            .par_iter()
            .map(|b| {
                let (mut v, mut bad, mut other) = (Vec::new(), 0, 0);
                for r in serde_json::Deserializer::from_slice(b).into_iter::<Raw>() {
                    let Ok(r) = r else {
                        bad += 1;
                        break;
                    };
                    if !only.is_empty() && !only.contains(&r.model_id) {
                        other += 1;
                        continue;
                    }
                    match to_rec(&r, topics) {
                        Some(rec) => v.push((r.model_id, rec)),
                        None => bad += 1,
                    }
                }
                (v, bad, other)
            })
            .collect();
        for (v, bad, other) in parsed {
            self.tally.unreadable += bad;
            self.tally.other_models += other;
            for (m, rec) in v {
                let w = match self.files.entry(m.clone()) {
                    std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        let d = self.out.join(m.replace(['/', ' '], "_"));
                        std::fs::create_dir_all(&d)?;
                        let mut w = BufWriter::new(std::fs::File::create(d.join(format!("{}.lbr", self.tag)))?);
                        w.write_all(MAGIC)?;
                        e.insert(w)
                    }
                };
                write_rec(w, &rec)?;
                let t = self.tally.records.entry(m).or_default();
                t.0 += 1;
                t.1 += rec.n_tok as u64;
            }
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<Tally> {
        self.flush()?;
        for w in self.files.values_mut() {
            w.flush()?;
        }
        Ok(self.tally)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: &str = r#"{"schema_version":1,"model_id":"m","request_id":"nb-server-1793819984-454","phase":"decode","n_tokens":1,"activations":[{"layer":0,"token_pos":0,"expert_ids":[3,1]},{"layer":2,"token_pos":0,"expert_ids":[0,2],"weights":[0.6,0.4]}]}"#;

    #[test]
    fn a_record_that_continues_a_context_has_only_the_tokens_it_computed() {
        // lemonade-burn numbers positions from the start of the kept context: two tokens at positions 546 and 547
        let burn = r#"{"schema_version":1,"model_id":"m","request_id":"lb-lfm2-1797916632-27","phase":"decode","n_tokens":548,"activations":[{"layer":0,"token_pos":546,"expert_ids":[3,1]},{"layer":1,"token_pos":546,"expert_ids":[0,2]},{"layer":0,"token_pos":547,"expert_ids":[5,1]},{"layer":1,"token_pos":547,"expert_ids":[4,2]}]}"#;
        let r = to_rec(&serde_json::from_str(burn).unwrap(), &TopicTable::default()).unwrap();
        assert_eq!((r.n_tok, r.n_layer, r.k), (2, 2, 2));
        assert_eq!(r.rows, vec![3, 1, 0, 2, 5, 1, 4, 2]);
        assert!(r.decode);
    }

    #[test]
    fn folds_a_tar_with_a_broken_file_and_a_foreign_model() {
        let tar = |bodies: &[&str]| {
            let mut t = Vec::new();
            for b in bodies {
                let mut h = [0u8; 512];
                h[..1].copy_from_slice(b"f");
                h[124..135].copy_from_slice(format!("{:011o}", b.len()).as_bytes());
                h[156] = b'0';
                t.extend(h);
                t.extend(b.as_bytes());
                t.resize(t.len().next_multiple_of(512), 0);
            }
            t.extend([0u8; 1024]);
            t
        };
        let pretty = A.replace("\":", "\": ").replace("454", "453");
        let foreign = A.replace("\"m\"", "\"other\"");
        let d = std::env::temp_dir().join(format!("lb-pack-fold-{}", std::process::id()));
        let mut f = Folder::new(&d, "t", vec!["m".into()], TopicTable::default());
        tar_files(&tar(&[A, "{\"model_id\":\"m\",", &pretty, &foreign])[..], |b| f.push(b)).unwrap();
        let t = f.finish().unwrap();
        assert_eq!((t.records["m"], t.unreadable, t.other_models), ((2, 2), 1, 1));
        let r = read_dir(&d.join("m")).unwrap();
        std::fs::remove_dir_all(&d).ok();
        assert_eq!((r[0].epoch, r[0].seq, r[1].seq), (1793819984, 453, 454)); // time order, not file order
        assert_eq!((r[0].row(0, 0), r[0].row(0, 1), r[0].row(0, 2)), (&[3u16, 1][..], &[NONE, NONE][..], &[0u16, 2][..]));
        assert!(r[0].decode && r[0].topic == NO_TOPIC);
    }

    #[test]
    fn request_times() {
        assert_eq!(time_of("nb-server-1793819984-454"), Some((1793819984, 454)));
        assert_eq!(time_of("probe-7"), None);
    }
}
