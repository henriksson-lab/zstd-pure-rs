// Compiles the vendored upstream zstd library (../../zstd/lib) so the parity
// tool can call the C implementation directly.
use std::path::Path;

fn main() {
    let lib = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../zstd/lib");
    let mut build = cc::Build::new();
    for dir in ["common", "compress", "decompress", "dictBuilder"] {
        for entry in std::fs::read_dir(lib.join(dir)).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|e| e == "c") {
                println!("cargo:rerun-if-changed={}", path.display());
                build.file(path);
            }
        }
    }
    build
        .include(&lib)
        .define("ZSTD_MULTITHREAD", None)
        .define("ZSTD_DISABLE_ASM", None)
        .define("ZSTD_LEGACY_SUPPORT", "0")
        .opt_level(3)
        .warnings(false)
        .compile("zstd_upstream");
    println!("cargo:rustc-link-lib=pthread");
}
