use std::{env, fs, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var_os("CARGO_FEATURE_RATTLE").is_none() {
        return;
    }
    assert_eq!(env::var("TARGET").unwrap(), "x86_64-unknown-linux-gnu");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../prototypes");
    for path in ["qdft", "MODULE.bazel", ".bazelrc", "../rattle/build/rattle"] {
        println!("cargo:rerun-if-changed={}", root.join(path).display());
    }
    let status = Command::new("bazel")
        .current_dir(&root)
        .args(["build", "//qdft:qdft_bridge", "//qdft:libqdft_rattle.so"])
        .status()
        .expect("could not start Bazel in the Rattle prototypes workspace");
    assert!(status.success(), "Rattle build or proof check failed");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let lib = "libqdft_rattle.so";
    let built_so = root.join("bazel-bin/qdft").join(lib);
    let staged_so = out.join(lib);
    let _ = fs::remove_file(&staged_so);
    fs::copy(&built_so, &staged_so).unwrap();
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=dylib=qdft_rattle");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", out.display());
}
