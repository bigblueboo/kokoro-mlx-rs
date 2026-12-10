use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/ane_bridge.mm");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let obj = out_dir.join("ane_bridge.o");
    let lib = out_dir.join("libane_bridge.a");

    let status = Command::new("clang++")
        .args([
            "-std=c++17",
            "-O3",
            "-mcpu=native",
            "-fno-exceptions",
            "-fno-rtti",
            "-fno-math-errno",
            "-fobjc-arc",
            "-mmacosx-version-min=15.0",
            "-c",
            "src/ane_bridge.mm",
            "-o",
        ])
        .arg(&obj)
        .status()
        .expect("invoke clang++ for ane_bridge.mm");
    assert!(status.success(), "clang++ failed compiling src/ane_bridge.mm");

    let status = Command::new("ar")
        .args(["rcs"])
        .arg(&lib)
        .arg(&obj)
        .status()
        .expect("invoke ar for libane_bridge.a");
    assert!(status.success(), "ar failed archiving libane_bridge.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=ane_bridge");
    println!("cargo:rustc-link-lib=c++");
    for fw in ["CoreML", "Metal", "CoreVideo", "IOSurface", "Accelerate", "Foundation"] {
        println!("cargo:rustc-link-lib=framework={fw}");
    }
}
