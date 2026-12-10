//! Construction time of the acoustic-side modules (counts toward the whole-command time).
//! Run: `heavy cargo run --release -p kokoro-mlx --example load_time`
use kokoro_mlx::decoder::Decoder;
use kokoro_mlx::f0n::F0NPredictor;
use kokoro_mlx::fftconv::FftConv1d;
use kokoro_mlx::weights::{fixtures_dir, Weights};
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let w = Weights::load_safetensors(fixtures_dir().join("weights.safetensors"))?;
    if std::env::args().any(|a| a == "--detail") {
        let d = Decoder::new_reference(&w)?;
        for (i, rb) in d.generator.resblocks.iter().chain(d.generator.noise_res.iter()).enumerate() {
            let t = Instant::now();
            let f = FftConv1d::from_conv(&rb.convs1[0], 64)?;
            let t1 = t.elapsed().as_secs_f64();
            f.weights().eval()?;
            println!("resblock {i}: C={} k={} build {:.1} ms, eval {:.1} ms", f.channels(), f.k(), t1 * 1e3, t.elapsed().as_secs_f64() * 1e3);
        }
        return Ok(());
    }
    for _ in 0..2 {
        let t = Instant::now();
        let _f = F0NPredictor::new(&w)?;
        let t1 = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let mut d = Decoder::new_reference(&w)?;
        let t2 = t.elapsed().as_secs_f64();
        let t = Instant::now();
        d.set_fast(true)?;
        let t3 = t.elapsed().as_secs_f64();
        println!("F0NPredictor::new {:.3} s, Decoder::new_reference {:.3} s, set_fast(true) {:.3} s", t1, t2, t3);
    }
    Ok(())
}
