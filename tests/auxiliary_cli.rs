#![cfg(feature = "cli")]

use std::process::Command;

#[test]
fn bench_validates_counts_and_accepts_negative_levels() {
    let bench = |iterations: &str| {
        Command::new(env!("CARGO_BIN_EXE_bench"))
            .env_remove("WRITE_OUR_FRAME")
            .args(["tests/fixtures/lorem.txt", "-1", iterations])
            .output()
            .unwrap()
    };
    for count in ["0", "invalid"] {
        assert_eq!(bench(count).status.code(), Some(2));
    }
    let out = bench("1");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stderr).contains("roundtrip OK"));
}

#[test]
fn train_distinguishes_usage_errors_from_read_failures() {
    let train = |mode: &str, size: &str| {
        Command::new(env!("CARGO_BIN_EXE_train"))
            .args([
                mode,
                size,
                "unused.dict",
                "tests/fixtures/lorem.txt/missing",
            ])
            .output()
            .unwrap()
    };
    assert_eq!(train("default", "invalid").status.code(), Some(2));
    assert_eq!(train("unknown", "1024").status.code(), Some(2));
    for mode in ["default", "legacy", "cover", "fastcover"] {
        let out = train(mode, "1024");
        assert_eq!(out.status.code(), Some(1));
        assert!(String::from_utf8_lossy(&out.stderr).contains("lorem.txt/missing"));
    }
}
