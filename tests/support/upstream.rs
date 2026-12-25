use std::env;
use std::path::PathBuf;

/// Resolve before a test changes the child process's working directory.
/// An explicitly selected reference must exist and differ from our CLI.
pub fn upstream() -> Option<PathBuf> {
    let ours = option_env!("CARGO_BIN_EXE_zstd").and_then(|path| std::fs::canonicalize(path).ok());
    let explicit = env::var_os("ZSTD_UPSTREAM_BIN").map(PathBuf::from);
    if let Some(path) = &explicit {
        if path.components().count() > 1 || path.is_file() {
            let bin = path
                .canonicalize()
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            assert_ne!(
                Some(&bin),
                ours.as_ref(),
                "ZSTD_UPSTREAM_BIN is the CLI under test"
            );
            return Some(bin);
        }
    }
    let name = explicit
        .clone()
        .unwrap_or_else(|| format!("zstd{}", env::consts::EXE_SUFFIX).into());
    let path = env::var_os("PATH").unwrap_or_default();
    let found = env::split_paths(&path)
        .filter_map(|dir| dir.join(&name).canonicalize().ok())
        .find(|bin| bin.is_file() && Some(bin) != ours.as_ref());
    assert!(
        explicit.is_none() || found.is_some(),
        "no independent ZSTD_UPSTREAM_BIN found for {}",
        name.display()
    );
    found
}
