fn main() {
    println!("cargo:rerun-if-env-changed=LLAVA_ENGINE_DIR");
    if std::env::var_os("CARGO_FEATURE_NATIVE").is_some() {
        let directory = std::env::var("LLAVA_ENGINE_DIR")
            .expect("Build the pinned C++ runtime and set LLAVA_ENGINE_DIR");
        println!("cargo:rustc-link-search=native={directory}");
        println!("cargo:rustc-link-lib=dylib=llava_engine");
    }
}
