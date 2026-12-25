use std::fs::File;
use std::io::BufReader;
use std::io::{self, Read};
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub type_id: u32,
}
impl Tensor {
    pub fn bytes(&self) -> u64 {
        let n = self.dims.iter().fold(1u64, |a, b| a.saturating_mul(*b));
        let (block, size) = quant(self.type_id);
        n.div_ceil(block).saturating_mul(size)
    }
}
#[derive(Debug, Clone)]
pub struct Gguf {
    pub version: u32,
    pub metadata: Vec<(String, Value)>,
    pub tensors: Vec<Tensor>,
}
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U64(u64),
    U64Array(Vec<u64>),
    String(String),
}
#[derive(Debug)]
pub enum Error {
    Io(io::Error),
    Invalid(&'static str),
    Unsupported(String),
}
impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "{e}"),
            Self::Invalid(s) => f.write_str(s),
            Self::Unsupported(s) => f.write_str(s),
        }
    }
}
impl std::error::Error for Error {}
fn quant(id: u32) -> (u64, u64) {
    match id {
        0 => (1, 4),
        1 => (1, 2),
        2 => (32, 18),
        3 => (32, 20),
        6 => (32, 22),
        7 => (32, 24),
        8 => (32, 34),
        9 => (32, 36),
        10 => (256, 84),
        11 => (256, 110),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        15 => (256, 292),
        16 => (256, 66),
        17 => (256, 74),
        18 => (256, 98),
        19 => (256, 50),
        20 => (32, 18),
        21 => (256, 110),
        22 => (256, 82),
        23 => (256, 136),
        24 => (256, 144),
        25 => (256, 176),
        26 => (256, 210),
        27 => (256, 292),
        28 => (256, 66),
        29 => (256, 74),
        31 => (1, 1),
        32 => (1, 2),
        33 => (1, 4),
        34..=39 => (1, 8),
        _ => (1, 4),
    }
}
struct R<Rd: Read> {
    r: Rd,
}
impl<Rd: Read> R<Rd> {
    fn raw(&mut self, n: usize) -> Result<Vec<u8>, Error> {
        let mut b = vec![0; n];
        self.r.read_exact(&mut b).map_err(|e| {
            if e.kind() == io::ErrorKind::UnexpectedEof {
                Error::Invalid("truncated GGUF")
            } else {
                Error::Io(e)
            }
        })?;
        Ok(b)
    }
    fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.raw(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(self.raw(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String, Error> {
        let n = self.u64()?;
        if n > 16 * 1024 * 1024 {
            return Err(Error::Invalid("unreasonable GGUF string length"));
        }
        Ok(String::from_utf8_lossy(&self.raw(n as usize)?).into_owned())
    }
    fn value(&mut self, t: u32) -> Result<Option<Value>, Error> {
        Ok(match t {
            0 => Some(Value::U64(self.raw(1)?[0] as u64)),
            1 => Some(Value::U64(self.raw(1)?[0] as i8 as i64 as u64)),
            2 => Some(Value::U64(
                u16::from_le_bytes(self.raw(2)?.try_into().unwrap()) as u64,
            )),
            3 => Some(Value::U64(
                i16::from_le_bytes(self.raw(2)?.try_into().unwrap()) as i64 as u64,
            )),
            4 | 5 => Some(Value::U64(self.u32()? as u64)),
            6 => {
                self.raw(4)?;
                None
            }
            7 => Some(Value::U64(self.raw(1)?[0] as u64)),
            8 => Some(Value::String(self.string()?)),
            9 => {
                let et = self.u32()?;
                let n = self.u64()?;
                if n > 1_000_000 {
                    return Err(Error::Invalid("unreasonable GGUF array length"));
                }
                let mut nums = Vec::new();
                let mut numeric = true;
                for _ in 0..n {
                    match self.value(et)? {
                        Some(Value::U64(v)) => nums.push(v),
                        _ => numeric = false,
                    }
                }
                if numeric {
                    Some(Value::U64Array(nums))
                } else {
                    None
                }
            }
            10 | 11 => Some(Value::U64(self.u64()?)),
            12 | 13 => {
                self.raw(8)?;
                None
            }
            _ => {
                return Err(Error::Unsupported(format!(
                    "unsupported GGUF metadata type {t}"
                )))
            }
        })
    }
}
pub fn read<Rd: Read>(input: Rd) -> Result<Gguf, Error> {
    let mut r = R { r: input };
    if r.raw(4)? != b"GGUF" {
        return Err(Error::Invalid("not a GGUF file"));
    }
    let version = r.u32()?;
    if version != 2 && version != 3 {
        return Err(Error::Unsupported(format!(
            "unsupported GGUF version {version}"
        )));
    }
    let nt = r.u64()?;
    let nk = r.u64()?;
    if nt > 1_000_000 || nk > 1_000_000 {
        return Err(Error::Invalid("unreasonable GGUF directory size"));
    }
    let mut metadata = Vec::new();
    for _ in 0..nk {
        let k = r.string()?;
        let t = r.u32()?;
        if let Some(v) = r.value(t)? {
            metadata.push((k, v));
        }
    }
    let mut tensors = Vec::with_capacity(nt as usize);
    for _ in 0..nt {
        let name = r.string()?;
        let nd = r.u32()?;
        if nd > 8 {
            return Err(Error::Invalid("unreasonable tensor dimension count"));
        }
        let mut dims = Vec::with_capacity(nd as usize);
        for _ in 0..nd {
            dims.push(r.u64()?)
        }
        let type_id = r.u32()?;
        r.raw(8)?;
        tensors.push(Tensor {
            name,
            dims,
            type_id,
        })
    }
    Ok(Gguf {
        version,
        metadata,
        tensors,
    })
}
pub fn read_path(path: &Path) -> Result<Gguf, Error> {
    read(BufReader::new(File::open(path)?))
}
fn st(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes())
}
fn meta(out: &mut Vec<u8>, k: &str, t: u32, v: u64) {
    st(out, k);
    out.extend(t.to_le_bytes());
    match t {
        4 => out.extend((v as u32).to_le_bytes()),
        _ => out.extend(v.to_le_bytes()),
    }
}
pub fn synthetic_header(
    layers: u32,
    embedding: u32,
    ffn: u32,
    kv_heads: u32,
    vocab: u32,
    quant: u32,
    name: &str,
) -> Vec<u8> {
    let hd = embedding / kv_heads.max(1);
    let mut ts = Vec::<(String, Vec<u64>)>::new();
    ts.push((
        "token_embd.weight".into(),
        vec![embedding as u64, vocab as u64],
    ));
    for i in 0..layers {
        let p = format!("blk.{i}.");
        for (s, d) in [
            ("attn_q.weight", vec![embedding as u64, embedding as u64]),
            (
                "attn_k.weight",
                vec![embedding as u64, (kv_heads * hd) as u64],
            ),
            (
                "attn_v.weight",
                vec![embedding as u64, (kv_heads * hd) as u64],
            ),
            (
                "attn_output.weight",
                vec![embedding as u64, embedding as u64],
            ),
            ("ffn_up.weight", vec![embedding as u64, ffn as u64]),
            ("ffn_down.weight", vec![ffn as u64, embedding as u64]),
        ] {
            ts.push((format!("{p}{s}"), d));
        }
    }
    ts.push(("output.weight".into(), vec![embedding as u64, vocab as u64]));
    let mut o = b"GGUF".to_vec();
    o.extend(3u32.to_le_bytes());
    o.extend((ts.len() as u64).to_le_bytes());
    o.extend(9u64.to_le_bytes());
    st(&mut o, "general.name");
    o.extend(8u32.to_le_bytes());
    st(&mut o, name);
    meta(&mut o, "general.file_type", 4, quant as u64);
    meta(&mut o, "llama.block_count", 4, layers as u64);
    meta(&mut o, "llama.embedding_length", 4, embedding as u64);
    meta(&mut o, "llama.feed_forward_length", 4, ffn as u64);
    meta(&mut o, "llama.attention.head_count_kv", 4, kv_heads as u64);
    meta(&mut o, "llama.attention.key_length", 4, hd as u64);
    meta(&mut o, "llama.attention.value_length", 4, hd as u64);
    st(&mut o, "tokenizer.ggml.tokens");
    o.extend(9u32.to_le_bytes());
    o.extend(8u32.to_le_bytes());
    o.extend((vocab as u64).to_le_bytes());
    for i in 0..vocab {
        st(&mut o, &format!("t{i}"))
    }
    for (name, dims) in ts {
        st(&mut o, &name);
        o.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            o.extend(d.to_le_bytes())
        }
        o.extend(quant.to_le_bytes());
        o.extend(0u64.to_le_bytes())
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    #[test]
    fn synthetic_v3_directory() {
        let b = synthetic_header(2, 512, 1024, 4, 64, 2, "fixture");
        let g = read(Cursor::new(b)).unwrap();
        assert_eq!(g.version, 3);
        assert_eq!(g.tensors.len(), 14);
        assert_eq!(
            g.metadata
                .iter()
                .find(|x| x.0 == "llama.block_count")
                .unwrap()
                .1,
            Value::U64(2)
        );
    }
    #[test]
    fn malformed_and_truncated() {
        assert!(read(Cursor::new(b"nope".to_vec())).is_err());
        let mut b = synthetic_header(1, 64, 128, 2, 8, 2, "bad");
        b.truncate(20);
        assert!(read(Cursor::new(b)).is_err());
    }
    #[test]
    fn version_two_header() {
        let mut b = synthetic_header(1, 64, 128, 2, 8, 2, "v2");
        b[4..8].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(read(Cursor::new(b)).unwrap().version, 2);
    }
    #[test]
    fn array_metadata_is_preserved() {
        let key = "qwen2.attention.head_count_kv";
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        st(&mut b, key);
        b.extend(9u32.to_le_bytes());
        b.extend(4u32.to_le_bytes());
        b.extend(3u64.to_le_bytes());
        for v in [4u32, 2, 2] {
            b.extend(v.to_le_bytes());
        }
        let g = read(Cursor::new(b)).unwrap();
        assert_eq!(g.metadata[0].0, key);
        assert_eq!(g.metadata[0].1, Value::U64Array(vec![4, 2, 2]));
    }
}
