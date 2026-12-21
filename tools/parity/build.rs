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
    // ZSTD_PARITY_OCF=1 builds upstream with
    // ZSTD_WINDOW_OVERFLOW_CORRECT_FREQUENTLY (as its fuzzing builds do);
    // pair it with RUSTFLAGS="--cfg zstd_overflow_correct_frequently" so
    // both sides run index overflow correction on small inputs.
    println!("cargo:rerun-if-env-changed=ZSTD_PARITY_OCF");
    if std::env::var("ZSTD_PARITY_OCF").is_ok_and(|v| v == "1") {
        build.define("ZSTD_WINDOW_OVERFLOW_CORRECT_FREQUENTLY", "1");
    }
    // Upstream allocates through zstd_parity_malloc (csrc/parity_alloc.c),
    // which can zero its allocations.
    let csrc = Path::new(env!("CARGO_MANIFEST_DIR")).join("csrc");
    println!("cargo:rerun-if-changed={}", csrc.display());
    build.file(csrc.join("parity_alloc.c"));
    // csrc/parity_dctx.c reads ZSTD_DCtx internals (dapiseq misuse mode).
    build.file(csrc.join("parity_dctx.c"));
    build.flag("-include").flag(csrc.join("parity_alloc.h").to_str().unwrap());
    build
        .include(&lib)
        .define("ZSTD_MULTITHREAD", None)
        .define("ZSTD_LEGACY_SUPPORT", "0")
        .opt_level(3)
        .warnings(false)
        .compile("zstd_upstream");
    println!("cargo:rustc-link-lib=pthread");
}
