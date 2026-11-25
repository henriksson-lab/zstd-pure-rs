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
    // ZSTD_PARITY_ASM=1 builds upstream as its default build does on
    // x86-64 (with the Huffman decoding loops in huf_decompress_amd64.S),
    // for speed comparisons; by default the C fallback loops are used.
    println!("cargo:rerun-if-env-changed=ZSTD_PARITY_ASM");
    if std::env::var("ZSTD_PARITY_ASM").is_ok_and(|v| v == "1") {
        build.file(lib.join("decompress/huf_decompress_amd64.S"));
    } else {
        build.define("ZSTD_DISABLE_ASM", None);
    }
    build
        .include(&lib)
        .define("ZSTD_MULTITHREAD", None)
        .define("ZSTD_LEGACY_SUPPORT", "0")
        .opt_level(3)
        .warnings(false)
        .compile("zstd_upstream");
    println!("cargo:rustc-link-lib=pthread");
}
