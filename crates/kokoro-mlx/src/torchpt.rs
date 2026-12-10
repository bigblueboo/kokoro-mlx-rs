//! Native reader for PyTorch zip checkpoints (`torch.save`, new zipfile format) holding f32
//! tensors: `kokoro-v1_0.pth` (a dict of state dicts) and `voices/*.pt` (a single tensor).
//! No Python, no pickle execution: the pickle stream is *interpreted* with a small opcode set and
//! exactly the globals `collections.OrderedDict`, `torch._utils._rebuild_tensor_v2` and
//! `torch.FloatStorage`. Anything else is refused rather than guessed.
//!
//! Adapted from `src/torchpt.rs` of kokoro-rust by Misha Denil (https://github.com/mdenil/kokoro-rust,
//! Apache-2.0, commit f6f6dbc903fb46752ee661d0877d783a91209d38); see NOTICE. Changes here: tensors
//! are produced as MLX `Array`s straight from the file bytes (one read of the file, one copy per
//! tensor into MLX; no intermediate `Vec<f32>` for contiguous views), and the key naming matches
//! `weights::Weights` (`<top>.<state_dict key>`, `module.` stripped, as `oracle/export_weights.py`).
//!
//! Restrictions: STORED (uncompressed) zip entries only, no zip64, little-endian storages.
//!
//! Resource bounds (a hostile file is refused, not trusted): the pickle stream is at most
//! `MAX_PICKLE_BYTES`, nests at most `MAX_DEPTH` deep and materialises at most `MAX_NODES` values
//! (memo reads count the size of what they copy, so a memo cannot amplify); tensors have rank
//! `<= MAX_RANK`, equal shape / stride ranks, dimensions that fit an `i32`, at most
//! `MAX_TENSOR_ELEMS` elements, and every index computation is checked against the storage.
//! Duplicate zip entries and duplicate (normalised) parameter keys are errors.

use anyhow::{bail, ensure, Context, Result};
use mlx_rs::Array;
use std::collections::HashMap;
use std::path::Path;

/// Largest accepted `data.pkl` (Kokoro's is 94 kB).
pub const MAX_PICKLE_BYTES: usize = 16 << 20;
/// Deepest accepted nesting of tuples / dicts (Kokoro's is 4).
pub const MAX_DEPTH: u32 = 32;
/// Most pickle values materialised, memo copies included (Kokoro's checkpoint: ~10 k).
pub const MAX_NODES: usize = 1 << 22;
/// Highest tensor rank accepted.
pub const MAX_RANK: usize = 8;
/// Most elements in one tensor (Kokoro's largest has 5.3 M).
pub const MAX_TENSOR_ELEMS: usize = 1 << 30;

struct Zip<'a> {
    bytes: &'a [u8],
    entries: HashMap<String, (usize, usize)>, // name -> (data offset, size)
}

fn u16le(b: &[u8], o: usize) -> Result<u16> {
    Ok(u16::from_le_bytes(b.get(o..o + 2).context("zip truncated")?.try_into().unwrap()))
}
fn u32le(b: &[u8], o: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(b.get(o..o + 4).context("zip truncated")?.try_into().unwrap()))
}

impl<'a> Zip<'a> {
    fn parse(bytes: &'a [u8]) -> Result<Self> {
        ensure!(bytes.len() >= 22, "not a zip file");
        let lo = bytes.len().saturating_sub(22 + 65535);
        let eocd = (lo..=bytes.len() - 22)
            .rev()
            .find(|&i| bytes[i..i + 4] == [0x50, 0x4b, 0x05, 0x06])
            .context("zip end-of-central-directory not found")?;
        let n = u16le(bytes, eocd + 10)? as usize;
        let cd_off = u32le(bytes, eocd + 16)? as usize;
        ensure!(cd_off != 0xFFFF_FFFF, "zip64 archives are not supported");
        let mut entries = HashMap::new();
        let mut p = cd_off;
        for _ in 0..n {
            ensure!(u32le(bytes, p)? == 0x0201_4b50, "bad central directory entry");
            let method = u16le(bytes, p + 10)?;
            let csize = u32le(bytes, p + 20)? as usize;
            let usize_ = u32le(bytes, p + 24)? as usize;
            let nlen = u16le(bytes, p + 28)? as usize;
            let xlen = u16le(bytes, p + 30)? as usize;
            let clen = u16le(bytes, p + 32)? as usize;
            let lho = u32le(bytes, p + 42)? as usize;
            let name = std::str::from_utf8(bytes.get(p + 46..p + 46 + nlen).context("zip truncated")?)?.to_string();
            ensure!(method == 0, "zip entry {name} is compressed (method {method}); only STORED is supported");
            ensure!(csize == usize_ && csize != 0xFFFF_FFFF, "zip entry {name}: unsupported sizes");
            ensure!(u32le(bytes, lho)? == 0x0403_4b50, "bad local header for {name}");
            let data = lho + 30 + u16le(bytes, lho + 26)? as usize + u16le(bytes, lho + 28)? as usize;
            ensure!(data.checked_add(csize).is_some_and(|end| end <= bytes.len()), "zip entry {name} out of range");
            ensure!(!entries.contains_key(&name), "duplicate zip entry {name}");
            entries.insert(name, (data, csize));
            p = p.checked_add(46 + nlen + xlen + clen).context("zip central directory overflows")?;
        }
        Ok(Self { bytes, entries })
    }

    fn get(&self, name: &str) -> Result<&'a [u8]> {
        let &(o, n) = self.entries.get(name).with_context(|| format!("zip entry {name} missing"))?;
        Ok(&self.bytes[o..o + n])
    }
}

#[derive(Clone, Debug, PartialEq)]
enum V {
    None,
    Bool,
    Int(i64),
    Str(String),
    Tuple(Vec<V>),
    Dict(Vec<(V, V)>),
    Global(String),
    Storage(String),
    Tensor { key: String, offset: usize, shape: Vec<usize>, stride: Vec<usize> },
    Mark,
}

fn as_usize_vec(v: &V) -> Result<Vec<usize>> {
    match v {
        V::Tuple(xs) => xs
            .iter()
            .map(|x| match x {
                V::Int(i) if *i >= 0 => Ok(*i as usize),
                _ => bail!("expected non-negative int"),
            })
            .collect(),
        _ => bail!("expected tuple of ints"),
    }
}

/// A value on the pickle stack with its nesting depth and size (values it contains, itself
/// included), so that limits are enforced without walking the value again.
#[derive(Clone)]
struct Item {
    v: V,
    depth: u32,
    nodes: usize,
}

impl Item {
    fn leaf(v: V) -> Self {
        Self { v, depth: 1, nodes: 1 }
    }
}

/// Combine `items` into a tuple / dict item, checking the depth limit.
fn node(items: Vec<Item>, make: impl FnOnce(Vec<V>) -> V) -> Result<Item> {
    let depth = 1 + items.iter().map(|i| i.depth).max().unwrap_or(0);
    ensure!(depth <= MAX_DEPTH, "pickle nests deeper than {MAX_DEPTH}");
    let nodes = 1 + items.iter().map(|i| i.nodes).sum::<usize>();
    Ok(Item { v: make(items.into_iter().map(|i| i.v).collect()), depth, nodes })
}

fn unpickle(data: &[u8]) -> Result<V> {
    ensure!(data.len() <= MAX_PICKLE_BYTES, "pickle of {} bytes exceeds {MAX_PICKLE_BYTES}", data.len());
    let mut stack: Vec<Item> = vec![];
    let mut memo: HashMap<u32, Item> = HashMap::new();
    // values materialised so far (each new value, plus the full size of every memo copy)
    let mut made = 0usize;
    let mut i = 0usize;
    let rd = |i: &mut usize, n: usize| -> Result<&[u8]> {
        let s = data.get(*i..i.checked_add(n).context("pickle offset overflows")?).context("pickle truncated")?;
        *i += n;
        Ok(s)
    };
    let pop_mark = |stack: &mut Vec<Item>| -> Result<Vec<Item>> {
        let pos = stack.iter().rposition(|v| matches!(v.v, V::Mark)).context("MARK not found")?;
        let items = stack.split_off(pos + 1);
        stack.pop();
        Ok(items)
    };
    loop {
        ensure!(made <= MAX_NODES, "pickle materialises more than {MAX_NODES} values");
        let op = *data.get(i).context("pickle ended without STOP")?;
        i += 1;
        made += 1;
        match op {
            0x80 => {
                rd(&mut i, 1)?; // PROTO
            }
            b'}' => stack.push(Item::leaf(V::Dict(vec![]))),
            b')' => stack.push(Item::leaf(V::Tuple(vec![]))),
            b']' => stack.push(Item::leaf(V::Tuple(vec![]))), // EMPTY_LIST (treated as a sequence)
            b'N' => stack.push(Item::leaf(V::None)),
            0x88 | 0x89 => stack.push(Item::leaf(V::Bool)),
            b'(' => stack.push(Item::leaf(V::Mark)),
            b'X' => {
                let n = u32::from_le_bytes(rd(&mut i, 4)?.try_into().unwrap()) as usize;
                stack.push(Item::leaf(V::Str(std::str::from_utf8(rd(&mut i, n)?)?.to_string())));
            }
            b'J' => stack.push(Item::leaf(V::Int(i32::from_le_bytes(rd(&mut i, 4)?.try_into().unwrap()) as i64))),
            b'K' => stack.push(Item::leaf(V::Int(rd(&mut i, 1)?[0] as i64))),
            b'M' => stack.push(Item::leaf(V::Int(u16::from_le_bytes(rd(&mut i, 2)?.try_into().unwrap()) as i64))),
            b'q' | b'r' => {
                let k = if op == b'q' { rd(&mut i, 1)?[0] as u32 } else { u32::from_le_bytes(rd(&mut i, 4)?.try_into().unwrap()) };
                let top = stack.last().context("BINPUT on empty stack")?;
                made = made.saturating_add(top.nodes);
                ensure!(made <= MAX_NODES, "pickle materialises more than {MAX_NODES} values");
                memo.insert(k, top.clone());
            }
            b'h' | b'j' => {
                let k = if op == b'h' { rd(&mut i, 1)?[0] as u32 } else { u32::from_le_bytes(rd(&mut i, 4)?.try_into().unwrap()) };
                let item = memo.get(&k).context("BINGET miss")?;
                made = made.saturating_add(item.nodes);
                ensure!(made <= MAX_NODES, "pickle materialises more than {MAX_NODES} values");
                stack.push(item.clone());
            }
            b'c' => {
                let rest = &data[i..];
                let a = rest.iter().position(|&b| b == b'\n').context("bad GLOBAL")?;
                let b = rest[a + 1..].iter().position(|&b| b == b'\n').context("bad GLOBAL")?;
                let module = std::str::from_utf8(&rest[..a])?;
                let name = std::str::from_utf8(&rest[a + 1..a + 1 + b])?;
                i += a + b + 2;
                let g = format!("{module}.{name}");
                ensure!(
                    matches!(g.as_str(), "collections.OrderedDict" | "torch._utils._rebuild_tensor_v2" | "torch.FloatStorage"),
                    "refusing unsupported pickle global {g}"
                );
                stack.push(Item::leaf(V::Global(g)));
            }
            b't' => {
                let items = pop_mark(&mut stack)?;
                stack.push(node(items, V::Tuple)?);
            }
            0x85..=0x87 => {
                let n = (op - 0x84) as usize;
                ensure!(stack.len() >= n, "TUPLE{n} underflow");
                let items = stack.split_off(stack.len() - n);
                stack.push(node(items, V::Tuple)?);
            }
            b'Q' => {
                let pid = stack.pop().context("BINPERSID underflow")?.v;
                match pid {
                    V::Tuple(t) if t.len() == 5 => match (&t[0], &t[1], &t[2]) {
                        (V::Str(kind), V::Global(g), V::Str(key)) if kind == "storage" && g == "torch.FloatStorage" => {
                            stack.push(Item::leaf(V::Storage(key.clone())))
                        }
                        _ => bail!("unsupported persistent id {t:?}"),
                    },
                    other => bail!("unsupported persistent id {other:?}"),
                }
            }
            b'R' => {
                let args = stack.pop().context("REDUCE underflow")?.v;
                let f = stack.pop().context("REDUCE underflow")?.v;
                match (f, args) {
                    (V::Global(g), V::Tuple(_)) if g == "collections.OrderedDict" => stack.push(Item::leaf(V::Dict(vec![]))),
                    (V::Global(g), V::Tuple(a)) if g == "torch._utils._rebuild_tensor_v2" => {
                        ensure!(a.len() >= 4, "_rebuild_tensor_v2 args");
                        let key = match &a[0] {
                            V::Storage(k) => k.clone(),
                            _ => bail!("tensor without storage"),
                        };
                        let offset = match &a[1] {
                            V::Int(o) if *o >= 0 => *o as usize,
                            _ => bail!("bad storage offset"),
                        };
                        let (shape, stride) = (as_usize_vec(&a[2])?, as_usize_vec(&a[3])?);
                        ensure!(shape.len() == stride.len(), "tensor shape {shape:?} and stride {stride:?} differ in rank");
                        ensure!(shape.len() <= MAX_RANK, "tensor rank {} exceeds {MAX_RANK}", shape.len());
                        stack.push(Item::leaf(V::Tensor { key, offset, shape, stride }));
                    }
                    (f, _) => bail!("unsupported REDUCE of {f:?}"),
                }
            }
            b'b' => {
                stack.pop().context("BUILD underflow")?; // state (e.g. OrderedDict._metadata): ignored
            }
            b's' | b'u' => {
                let items = if op == b's' {
                    let v = stack.pop().context("SETITEM underflow")?;
                    let k = stack.pop().context("SETITEM underflow")?;
                    vec![k, v]
                } else {
                    let items = pop_mark(&mut stack)?;
                    ensure!(items.len() % 2 == 0, "SETITEMS odd count");
                    items
                };
                let Some(dict) = stack.last_mut() else { bail!("SETITEM on empty stack") };
                let V::Dict(d) = &mut dict.v else { bail!("SETITEM on non-dict") };
                for it in &items {
                    dict.depth = dict.depth.max(1 + it.depth);
                    dict.nodes += it.nodes;
                }
                ensure!(dict.depth <= MAX_DEPTH, "pickle nests deeper than {MAX_DEPTH}");
                let mut it = items.into_iter();
                while let (Some(k), Some(v)) = (it.next(), it.next()) {
                    d.push((k.v, v.v));
                }
            }
            b'.' => return Ok(stack.pop().context("empty stack at STOP")?.v),
            other => bail!("unsupported pickle opcode 0x{other:02x} at {}", i - 1),
        }
    }
}

struct Loader<'a> {
    zip: Zip<'a>,
    prefix: String,
}

/// Little-endian f32 bytes -> MLX array of `shape` (copied into MLX-owned memory).
fn array_from_le_bytes(bytes: &[u8], shape: &[usize]) -> Result<Array> {
    let shape: Vec<i32> = shape.iter().map(|&d| i32::try_from(d).context("dimension too large")).collect::<Result<_>>()?;
    // SAFETY: f32 has no invalid bit patterns; align_to only yields an aligned middle part.
    let (head, floats, tail) = unsafe { bytes.align_to::<f32>() };
    if head.is_empty() && tail.is_empty() && cfg!(target_endian = "little") {
        return Ok(Array::from_slice(floats, &shape));
    }
    let v: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    Ok(Array::from_slice(&v, &shape))
}

impl<'a> Loader<'a> {
    fn new(bytes: &'a [u8]) -> Result<(Self, V)> {
        let zip = Zip::parse(bytes)?;
        let pkl = zip.entries.keys().find(|k| k.ends_with("/data.pkl")).context("no data.pkl in checkpoint")?.clone();
        let prefix = pkl.trim_end_matches("data.pkl").to_string();
        if let Ok(bo) = zip.get(&format!("{prefix}byteorder")) {
            ensure!(bo == b"little", "unsupported byteorder {:?}", String::from_utf8_lossy(bo));
        }
        let root = unpickle(zip.get(&pkl)?)?;
        Ok((Self { zip, prefix }, root))
    }

    fn tensor(&self, v: &V) -> Result<Array> {
        let V::Tensor { key, offset, shape, stride } = v else { bail!("expected tensor, got {v:?}") };
        let raw = self.zip.get(&format!("{}data/{key}", self.prefix))?;
        tensor_from_storage(raw, key, *offset, shape, stride)
    }
}

/// The f32 view `(offset, shape, stride)` (in elements) of a little-endian storage, copied into
/// an MLX array. Every limit and index computation is checked (see the module docs).
fn tensor_from_storage(raw: &[u8], key: &str, offset: usize, shape: &[usize], stride: &[usize]) -> Result<Array> {
    ensure!(shape.len() == stride.len(), "tensor {key}: shape {shape:?} and stride {stride:?} differ in rank");
    ensure!(shape.len() <= MAX_RANK, "tensor {key}: rank {} exceeds {MAX_RANK}", shape.len());
    ensure!(shape.iter().all(|&d| d <= i32::MAX as usize), "tensor {key}: dimension of {shape:?} exceeds i32");
    let numel = shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d)).context("tensor element count overflows")?;
    ensure!(numel <= MAX_TENSOR_ELEMS, "tensor {key}: {numel} elements exceed {MAX_TENSOR_ELEMS}");
    ensure!(raw.len() % 4 == 0, "storage {key} size not a multiple of 4");
    let storage_elems = raw.len() / 4;
    if numel == 0 {
        return array_from_le_bytes(&[], shape);
    }
    // Last element the view touches: offset + sum((d - 1) * s), checked.
    let mut last = offset;
    for (&d, &st) in shape.iter().zip(stride) {
        last = (d - 1).checked_mul(st).and_then(|x| last.checked_add(x)).context("tensor view offset overflows")?;
    }
    ensure!(last < storage_elems, "tensor view exceeds storage {key} ({last} >= {storage_elems} elements)");
    let mut contiguous = true;
    let mut expect = 1usize;
    for d in (0..shape.len()).rev() {
        if shape[d] != 1 && stride[d] != expect {
            contiguous = false;
        }
        expect *= shape[d]; // <= numel: no overflow
    }
    if contiguous {
        // A row-major contiguous view is a plain byte range of its storage (last = offset + numel - 1).
        return array_from_le_bytes(&raw[4 * offset..4 * (offset + numel)], shape);
    }
    // Generic strided view (not present in the Kokoro checkpoints, kept for robustness). Every
    // offset is <= `last`, checked above.
    let nd = shape.len();
    let mut idx = vec![0usize; nd];
    let mut out = Vec::with_capacity(numel);
    for _ in 0..numel {
        let off = offset + idx.iter().zip(stride).map(|(i, s)| i * s).sum::<usize>();
        out.push(f32::from_le_bytes(raw[4 * off..4 * off + 4].try_into().unwrap()));
        for d in (0..nd).rev() {
            idx[d] += 1;
            if idx[d] < shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    let shape: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
    Ok(Array::from_slice(&out, &shape))
}

fn key_str(v: &V) -> Result<&str> {
    match v {
        V::Str(s) => Ok(s),
        other => bail!("non-string dict key {other:?}"),
    }
}

fn read(path: &Path) -> Result<Vec<u8>> {
    std::fs::read(path).with_context(|| format!("reading {}", path.display()))
}

/// Load `kokoro-v1_0.pth`: `{submodule: state_dict}` -> flat `"submodule.param"` map. A leading
/// `module.` inside a sub-state-dict is stripped, as `KModel.__init__` does on its fallback path.
pub fn load_kmodel_checkpoint(path: &Path) -> Result<HashMap<String, Array>> {
    let bytes = read(path)?;
    load_kmodel_checkpoint_bytes(&bytes).with_context(|| format!("parsing {}", path.display()))
}

pub fn load_kmodel_checkpoint_bytes(bytes: &[u8]) -> Result<HashMap<String, Array>> {
    let (ld, root) = Loader::new(bytes)?;
    let V::Dict(top) = root else { bail!("checkpoint root is not a dict") };
    let mut out = HashMap::new();
    for (k, sd) in &top {
        let sub = key_str(k)?;
        let V::Dict(items) = sd else { bail!("{sub} is not a state dict") };
        for (pk, t) in items {
            let name = key_str(pk)?;
            let name = name.strip_prefix("module.").unwrap_or(name);
            let key = format!("{sub}.{name}");
            ensure!(!out.contains_key(&key), "duplicate parameter {key} (after stripping `module.`)");
            out.insert(key, ld.tensor(t)?);
        }
    }
    Ok(out)
}

/// Load a voice pack (a single tensor, expected `[510, 1, 256]`).
pub fn load_voice_pack(path: &Path) -> Result<Array> {
    let bytes = read(path)?;
    let (ld, root) = Loader::new(&bytes).with_context(|| format!("parsing {}", path.display()))?;
    let t = ld.tensor(&root)?;
    let s = t.shape();
    ensure!(s.len() == 3 && s[1] == 1 && s[2] == 256, "{}: unexpected voice pack shape {s:?}", path.display());
    Ok(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A STORED zip with the given entries (CRCs are not checked by the reader, left 0).
    fn zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = vec![];
        let mut cd = vec![];
        for (name, data) in entries {
            let lho = out.len() as u32;
            let mut lh = vec![0u8; 30];
            lh[0..4].copy_from_slice(&0x0403_4b50u32.to_le_bytes());
            lh[18..22].copy_from_slice(&(data.len() as u32).to_le_bytes());
            lh[22..26].copy_from_slice(&(data.len() as u32).to_le_bytes());
            lh[26..28].copy_from_slice(&(name.len() as u16).to_le_bytes());
            out.extend_from_slice(&lh);
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(data);
            let mut c = vec![0u8; 46];
            c[0..4].copy_from_slice(&0x0201_4b50u32.to_le_bytes());
            c[20..24].copy_from_slice(&(data.len() as u32).to_le_bytes());
            c[24..28].copy_from_slice(&(data.len() as u32).to_le_bytes());
            c[28..30].copy_from_slice(&(name.len() as u16).to_le_bytes());
            c[42..46].copy_from_slice(&lho.to_le_bytes());
            cd.extend_from_slice(&c);
            cd.extend_from_slice(name.as_bytes());
        }
        let cd_off = out.len() as u32;
        out.extend_from_slice(&cd);
        let mut e = vec![0u8; 22];
        e[0..4].copy_from_slice(&0x0605_4b50u32.to_le_bytes());
        e[8..10].copy_from_slice(&(entries.len() as u16).to_le_bytes());
        e[10..12].copy_from_slice(&(entries.len() as u16).to_le_bytes());
        e[12..16].copy_from_slice(&(cd.len() as u32).to_le_bytes());
        e[16..20].copy_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&e);
        out
    }

    fn s(x: &str) -> Vec<u8> {
        let mut v = vec![b'X'];
        v.extend_from_slice(&(x.len() as u32).to_le_bytes());
        v.extend_from_slice(x.as_bytes());
        v
    }

    /// `_rebuild_tensor_v2(storage "0", offset 0, shape (1,), stride (1,), False, {})`.
    fn tensor_pickle() -> Vec<u8> {
        let mut p = b"ctorch._utils\n_rebuild_tensor_v2\n((".to_vec();
        p.extend(s("storage"));
        p.extend_from_slice(b"ctorch\nFloatStorage\n");
        p.extend(s("0"));
        p.extend(s("cpu"));
        p.extend_from_slice(b"K\x01tQK\x00K\x01\x85K\x01\x85\x89}tR");
        p
    }

    /// `{"m": OrderedDict(names -> tensor)}` as a checkpoint zip.
    fn checkpoint(names: &[&str]) -> Vec<u8> {
        let mut p = b"\x80\x02}(".to_vec();
        p.extend(s("m"));
        p.extend_from_slice(b"ccollections\nOrderedDict\n)R(");
        for n in names {
            p.extend(s(n));
            p.extend(tensor_pickle());
        }
        p.extend_from_slice(b"uu.");
        zip(&[("a/data.pkl", &p), ("a/data/0", &1.5f32.to_le_bytes())])
    }

    #[test]
    fn crafted_checkpoint_loads() {
        let m = load_kmodel_checkpoint_bytes(&checkpoint(&["module.w"])).unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!(m["m.w"].as_slice::<f32>(), &[1.5]);
    }

    #[test]
    fn duplicate_normalised_keys_are_rejected() {
        let e = load_kmodel_checkpoint_bytes(&checkpoint(&["module.w", "w"])).unwrap_err();
        assert!(format!("{e:#}").contains("duplicate parameter m.w"), "{e:#}");
    }

    #[test]
    fn duplicate_zip_entries_are_rejected() {
        let z = zip(&[("a/data.pkl", b"N."), ("a/data.pkl", b"N.")]);
        let e = Zip::parse(&z).err().unwrap();
        assert!(format!("{e:#}").contains("duplicate zip entry"), "{e:#}");
    }

    #[test]
    fn deep_nesting_is_rejected() {
        let mut p = b"\x80\x02)".to_vec();
        p.extend(std::iter::repeat_n(0x85u8, 40)); // TUPLE1, 40 levels
        p.push(b'.');
        let e = unpickle(&p).unwrap_err();
        assert!(e.to_string().contains("nests deeper"), "{e}");
    }

    #[test]
    fn memo_amplification_is_rejected() {
        // t = (); then 14 times: t = (t, t, t) through the memo: 3^14 = 4.8 M values if copied
        // naively; depth 15 <= 32, so the value budget is the limit that must fire.
        let mut p = b"\x80\x02)q\x00".to_vec();
        for _ in 0..14 {
            p.extend_from_slice(b"h\x00h\x00h\x00\x87q\x00");
        }
        p.push(b'.');
        let e = unpickle(&p).unwrap_err();
        assert!(e.to_string().contains("materialises more than"), "{e}");
    }

    #[test]
    fn tensor_views_are_checked() {
        let raw: Vec<u8> = (0..6).flat_map(|i| (i as f32).to_le_bytes()).collect();
        // rank mismatch
        assert!(tensor_from_storage(&raw, "k", 0, &[2, 2], &[2]).is_err());
        // beyond the storage
        assert!(tensor_from_storage(&raw, "k", 1, &[6], &[1]).is_err());
        assert!(tensor_from_storage(&raw, "k", 0, &[2, 3], &[4, 1]).is_err());
        // overflowing stride / offset / element count
        assert!(tensor_from_storage(&raw, "k", 0, &[2, 2], &[usize::MAX, 1]).is_err());
        assert!(tensor_from_storage(&raw, "k", usize::MAX, &[1], &[1]).is_err());
        assert!(tensor_from_storage(&raw, "k", 0, &[1 << 40, 1 << 40], &[0, 0]).is_err());
        // too many dimensions
        assert!(tensor_from_storage(&raw, "k", 0, &[1; 9], &[1; 9]).is_err());
        // a valid transposed view [2, 3] of a [3, 2] storage
        let t = tensor_from_storage(&raw, "k", 0, &[2, 3], &[1, 2]).unwrap();
        assert_eq!(t.as_slice::<f32>(), &[0.0, 2.0, 4.0, 1.0, 3.0, 5.0]);
        // a valid contiguous view with an offset, and an empty one
        let t = tensor_from_storage(&raw, "k", 2, &[2, 2], &[2, 1]).unwrap();
        assert_eq!(t.as_slice::<f32>(), &[2.0, 3.0, 4.0, 5.0]);
        assert_eq!(tensor_from_storage(&raw, "k", 100, &[0, 3], &[3, 1]).unwrap().size(), 0);
    }

    #[test]
    fn truncated_and_oversized_pickles_are_rejected() {
        assert!(unpickle(b"\x80\x02X\xff\xff\xff\xff").is_err());
        assert!(unpickle(&vec![b'N'; MAX_PICKLE_BYTES + 1]).is_err());
        assert!(unpickle(b"\x80\x02cos\nsystem\n.").is_err());
    }
}
