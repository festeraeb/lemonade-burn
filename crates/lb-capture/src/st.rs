//! A small safetensors writer and reader: 8-byte little-endian header length, a JSON
//! header, then the tensors' bytes back to back. Python reads the files with
//! `safetensors.numpy.load_file`. Only what captures need: F32 and U32, row-major.

use serde_json::{json, Map, Value};
use std::io::Write;
use std::path::Path;

#[derive(Clone, Debug, PartialEq)]
pub enum Data {
    F32(Vec<f32>),
    U32(Vec<u32>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Data,
}

impl Tensor {
    pub fn f32(name: impl Into<String>, shape: Vec<usize>, data: Vec<f32>) -> Self {
        Self { name: name.into(), shape, data: Data::F32(data) }
    }

    pub fn u32(name: impl Into<String>, shape: Vec<usize>, data: Vec<u32>) -> Self {
        Self { name: name.into(), shape, data: Data::U32(data) }
    }

    fn len(&self) -> usize {
        match &self.data {
            Data::F32(v) => v.len(),
            Data::U32(v) => v.len(),
        }
    }

    pub fn nbytes(&self) -> usize {
        self.len() * 4
    }
}

/// Header and total size for `tensors` in the order given.
fn header(tensors: &[Tensor], metadata: &[(String, String)]) -> Result<Vec<u8>, String> {
    let mut h = Map::new();
    if !metadata.is_empty() {
        let m: Map<String, Value> = metadata.iter().map(|(k, v)| (k.clone(), Value::String(v.clone()))).collect();
        h.insert("__metadata__".into(), Value::Object(m));
    }
    let mut off = 0usize;
    for t in tensors {
        if t.shape.iter().product::<usize>() != t.len() {
            return Err(format!("tensor {}: shape {:?} does not hold {} values", t.name, t.shape, t.len()));
        }
        if t.name == "__metadata__" || h.contains_key(&t.name) {
            return Err(format!("tensor name {} is taken", t.name));
        }
        let dtype = match t.data {
            Data::F32(_) => "F32",
            Data::U32(_) => "U32",
        };
        h.insert(t.name.clone(), json!({"dtype": dtype, "shape": t.shape, "data_offsets": [off, off + t.nbytes()]}));
        off += t.nbytes();
    }
    let mut bytes = serde_json::to_vec(&Value::Object(h)).map_err(|e| e.to_string())?;
    while bytes.len() % 8 != 0 {
        bytes.push(b' ');
    }
    Ok(bytes)
}

/// Write `tensors` to `path` through a temporary file beside it, so a reader never sees a
/// partial file. Returns the bytes written.
pub fn write(path: &Path, tensors: &[Tensor], metadata: &[(String, String)]) -> Result<u64, String> {
    let head = header(tensors, metadata)?;
    let dir = path.parent().ok_or("capture path has no directory")?;
    let name = path.file_name().and_then(|n| n.to_str()).ok_or("capture path has no file name")?;
    let tmp = dir.join(format!(".{name}.tmp"));
    let run = || -> std::io::Result<u64> {
        let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        f.write_all(&(head.len() as u64).to_le_bytes())?;
        f.write_all(&head)?;
        let mut n = 8 + head.len() as u64;
        for t in tensors {
            match &t.data {
                Data::F32(v) => {
                    for x in v {
                        f.write_all(&x.to_le_bytes())?;
                    }
                }
                Data::U32(v) => {
                    for x in v {
                        f.write_all(&x.to_le_bytes())?;
                    }
                }
            }
            n += t.nbytes() as u64;
        }
        f.flush()?;
        drop(f);
        std::fs::rename(&tmp, path)?;
        Ok(n)
    };
    run().map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("writing {}: {e}", path.display())
    })
}

/// Read a file this module wrote (tests and check tools; Python uses the safetensors package).
pub fn read(path: &Path) -> Result<(Vec<Tensor>, Vec<(String, String)>), String> {
    let b = std::fs::read(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
    if b.len() < 8 {
        return Err("file is shorter than its header length".into());
    }
    let n = u64::from_le_bytes(b[..8].try_into().unwrap()) as usize;
    let body = b.get(8 + n..).ok_or("header runs past the end of the file")?;
    let h: Map<String, Value> = serde_json::from_slice(&b[8..8 + n]).map_err(|e| format!("header: {e}"))?;
    let mut meta = Vec::new();
    let mut found: Vec<(usize, Tensor)> = Vec::new();
    for (name, v) in &h {
        if name == "__metadata__" {
            for (k, x) in v.as_object().ok_or("metadata is not an object")? {
                meta.push((k.clone(), x.as_str().ok_or("metadata value is not a string")?.to_string()));
            }
            continue;
        }
        let shape: Vec<usize> =
            v["shape"].as_array().ok_or("no shape")?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect();
        let off = v["data_offsets"].as_array().ok_or("no offsets")?;
        let (a, z) = (off[0].as_u64().ok_or("offset")? as usize, off[1].as_u64().ok_or("offset")? as usize);
        let raw = body.get(a..z).ok_or_else(|| format!("tensor {name} runs past the end of the file"))?;
        let words = raw.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]);
        let data = match v["dtype"].as_str() {
            Some("F32") => Data::F32(words.map(f32::from_le_bytes).collect()),
            Some("U32") => Data::U32(words.map(u32::from_le_bytes).collect()),
            other => return Err(format!("tensor {name}: dtype {other:?} is not one this reader knows")),
        };
        found.push((a, Tensor { name: name.clone(), shape, data }));
    }
    found.sort_by_key(|(a, _)| *a);
    meta.sort();
    Ok((found.into_iter().map(|(_, t)| t).collect(), meta))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_layout() {
        let dir = std::env::temp_dir().join(format!("lb-capture-st-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.safetensors");
        let ts = vec![Tensor::u32("token_ids", vec![3], vec![5, 6, 7]), Tensor::f32("l_out-2", vec![2, 2], vec![1.0, -2.0, 0.5, 4.0])];
        let meta = vec![("schema".to_string(), "1".to_string())];
        let n = write(&path, &ts, &meta).unwrap();
        let raw = std::fs::read(&path).unwrap();
        assert_eq!(n as usize, raw.len());
        let hl = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
        assert_eq!(hl % 8, 0);
        assert_eq!(raw.len(), 8 + hl + 12 + 16);
        assert!(!dir.join(".a.safetensors.tmp").exists());
        let (back, m) = read(&path).unwrap();
        assert_eq!(back, ts);
        assert_eq!(m, meta);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_wrong_shape_is_refused() {
        let t = Tensor::f32("x", vec![2, 3], vec![0.0; 5]);
        assert!(write(Path::new("/nonexistent-dir/x.safetensors"), &[t], &[]).unwrap_err().contains("does not hold"));
    }
}
