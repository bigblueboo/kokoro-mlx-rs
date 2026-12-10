//! Round-3 shape probes (review 3.2 / 3.5 / 3.6): time of the generator's frequency-domain
//! channel mixing as a function of the tile count S, for the current real-block layout
//! `[nf, S, 2C] x [nf, 2C, 2C]` and the compact complex layout `[nf, 2S, C] x [nf, C, 2C]`
//! (half the weight bytes, twice the product rows), plus Winograd F(4, 3) `[6, T/4, C] x [6, C, C]`.
//! Each measurement chains `REP` independent GEMMs on distinct weight copies (so no cache reuse
//! across them, as in the real chain of convs) inside one eval.
//!
//! `heavy cargo run --release -p kokoro-mlx --example probe_r3`

use anyhow::Result;
use mlx_rs::{ops, random, Array};
use std::time::Instant;

const REP: usize = 12;

fn time(f: &dyn Fn() -> Result<Vec<Array>>) -> Result<f64> {
    let mut v = vec![];
    for _ in 0..9 {
        let t = Instant::now();
        let outs = f()?;
        mlx_rs::transforms::eval(outs.iter())?;
        v.push(t.elapsed().as_secs_f64());
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Ok(v[4] / REP as f64 * 1e3)
}

fn main() -> Result<()> {
    mlx_rs::memory::set_cache_limit(1 << 30)?;
    for &(c, nf) in &[(256i32, 32i32), (128, 32)] {
        let wr: Vec<Array> = (0..REP).map(|_| random::normal::<f32>(&[nf, 2 * c, 2 * c], None, None, None)).collect::<Result<_, _>>()?;
        let wc: Vec<Array> = (0..REP).map(|_| random::normal::<f32>(&[nf, c, 2 * c], None, None, None)).collect::<Result<_, _>>()?;
        let ww: Vec<Array> = (0..REP).map(|_| random::normal::<f32>(&[6, c, c], None, None, None)).collect::<Result<_, _>>()?;
        mlx_rs::transforms::eval(wr.iter().chain(wc.iter()).chain(ww.iter()))?;
        println!("C = {c}, {nf} slots: weights real-block {:.1} MB, compact {:.1} MB, winograd {:.1} MB per conv", (nf * 4 * c * c * 4) as f64 / 1e6, (nf * 2 * c * c * 4) as f64 / 1e6, (6 * c * c * 4) as f64 / 1e6);
        println!("{:>6} {:>7} {:>10} {:>10} {:>10}   (ms per GEMM; T = 62 S, k = 3 tiles)", "S", "T", "real", "compact", "wino");
        for &s in &[8, 16, 32, 64, 96, 128, 192, 256, 512, 1024] {
            let x = random::normal::<f32>(&[nf, s, 2 * c], None, None, None)?;
            let xc = random::normal::<f32>(&[nf, 2 * s, c], None, None, None)?;
            let t = 62 * s;
            let xw = random::normal::<f32>(&[6, (t + 3) / 4, c], None, None, None)?;
            mlx_rs::transforms::eval([&x, &xc, &xw])?;
            let a = time(&|| Ok(wr.iter().map(|w| ops::matmul(&x, w)).collect::<Result<_, _>>()?))?;
            let b = time(&|| Ok(wc.iter().map(|w| ops::matmul(&xc, w)).collect::<Result<_, _>>()?))?;
            let d = time(&|| Ok(ww.iter().map(|w| ops::matmul(&xw, w)).collect::<Result<_, _>>()?))?;
            println!("{s:6} {t:7} {a:10.3} {b:10.3} {d:10.3}");
        }
    }
    Ok(())
}
