// Builds the vendored upstream library so targets can compare against it.
use std::path::Path;

fn main() {
    let lib = Path::new(env!("CARGO_MANIFEST_DIR")).join("../zstd/lib");
    let mut build = cc::Build::new();
    for dir in ["common", "compress", "decompress"] {
        for entry in std::fs::read_dir(lib.join(dir)).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|e| e == "c") {
                build.file(path);
            }
        }
    }
    build
        .include(&lib)
        .define("ZSTD_MULTITHREAD", None)
        .define("ZSTD_DISABLE_ASM", None)
        .define("ZSTD_LEGACY_SUPPORT", "0")
        .opt_level(2)
        .warnings(false)
        .compile("zstd_upstream");
    println!("cargo:rustc-link-lib=pthread");
}
