//! Kokoro-82M inference on MLX for Apple Silicon.

// MLX's Metal backend, Accelerate (`accel.rs`) and the NEON kernels in `cpu_math.rs` need an
// Apple Silicon Mac; fail the build with a clear message rather than deep inside mlx-sys.
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
compile_error!("kokoro-mlx supports only macOS on Apple Silicon (aarch64-apple-darwin)");

pub mod weights;
pub mod torchpt;

// The whole model (text side -> F0/N -> decoder), voices, native checkpoint loading.
pub mod model;

// Text side: ALBERT, text encoder, duration predictor, alignment.
pub mod nn;
pub mod albert;
pub mod text_encoder;
pub mod duration;
pub mod accel;
pub mod text_cpu;
pub mod cpu_math;
pub mod sme;
pub mod cpu_team;

// Acoustic side: F0/N predictor, decoder, iSTFTNet generator.
pub mod f0n;
pub mod decoder;
pub mod istftnet;
pub mod stft;
pub mod fftconv;
pub mod adain;
pub mod hostarray;

// A second acoustic engine on the CPU (Accelerate + NEON), for heterogeneous scheduling.
pub mod cpu_vocoder;

// Opt-in Neural Engine + Metal folded hybrid generator lane (`--ane-dir`).
pub mod ane;
