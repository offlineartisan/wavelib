use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    if env::var_os("CARGO_FEATURE_RATTLE").is_none() {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir
        .join("../../..")
        .canonicalize()
        .expect("canonicalize repo root");
    let prototypes_dir = repo_root.join("prototypes");
    let proto_pkg = prototypes_dir.join("wavelib");

    for rel in [
        "BUILD.bazel",
        "src/lib.rt",
        "proofs/Lib.antt",
        "dwt_core/BUILD.bazel",
        "dwt_core/src/lib.rt",
        "dwt_core/specs/Lib.antt",
        "dwt_core/proofs/Lib.antt",
        "dwt_core/proofs/Invariants.antt",
        "dwt_core/proofs/WaveletTheorems.antt",
        "modwt_core/BUILD.bazel",
        "modwt_core/src/lib.rt",
        "modwt_core/specs/Lib.antt",
        "modwt_core/proofs/Lib.antt",
        "modwt_core/proofs/Invariants.antt",
        "modwt_core/proofs/ModwtTheorems.antt",
        "opt_wavelib/BUILD.bazel",
        "opt_wavelib/src/lib.rt",
        "opt_wavelib/specs/Lib.antt",
        "opt_wavelib/proofs/Lib.antt",
        "opt_wavelib/proofs/Invariants.antt",
    ] {
        println!("cargo:rerun-if-changed={}", proto_pkg.join(rel).display());
    }

    let status = Command::new("bazel")
        .current_dir(&prototypes_dir)
        .args([
            "build",
            "//wavelib:wavelib_bridge",
            "//wavelib:libwavelib_rattle.so",
        ])
        .status()
        .expect("spawn bazel for wavelib");
    assert!(status.success(), "bazel build for wavelib failed");

    let built_so = prototypes_dir.join("bazel-bin/wavelib/libwavelib_rattle.so");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let staged_so = out_dir.join("libwavelib_rattle.so");
    let _ = fs::remove_file(&staged_so);
    fs::copy(&built_so, &staged_so).expect("stage libwavelib_rattle.so");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=dylib=wavelib_rattle");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", out_dir.display());
}
