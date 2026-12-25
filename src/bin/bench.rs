use clap::Parser;
use std::env;
use std::fs;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;
use zstd_pure_rs::common::error::{ERR_getErrorName, ERR_isError};
use zstd_pure_rs::prelude::ZSTD_decompress;
use zstd_pure_rs::prelude::{ZSTD_compress, ZSTD_compressBound};

#[derive(Parser)]
struct Args {
    path: PathBuf,
    #[arg(default_value_t = 3, allow_negative_numbers = true)]
    level: i32,
    #[arg(default_value = "3")]
    iterations: NonZeroUsize,
}

fn main() -> std::io::Result<ExitCode> {
    let Args {
        path,
        level,
        iterations,
    } = Args::parse();
    let iterations = iterations.get();
    let payload = fs::read(&path)?;
    eprintln!(
        "file={} size={} level={} iters={}",
        path.display(),
        payload.len(),
        level,
        iterations
    );

    let mut compressed = vec![0u8; ZSTD_compressBound(payload.len()).max(64)];
    let mut decoded = vec![0u8; payload.len()];

    // Warm up + correctness check
    let n = ZSTD_compress(&mut compressed, &payload, level);
    if ERR_isError(n) {
        eprintln!("compress err: {}", ERR_getErrorName(n));
        return Ok(ExitCode::FAILURE);
    }
    if let Some(p) = env::var_os("WRITE_OUR_FRAME") {
        fs::write(&p, &compressed[..n])?;
        eprintln!("wrote our frame to {}", PathBuf::from(p).display());
    }
    let d = ZSTD_decompress(&mut decoded, &compressed[..n]);
    if ERR_isError(d) {
        eprintln!("decompress err: {}", ERR_getErrorName(d));
        return Ok(ExitCode::FAILURE);
    }
    decoded.truncate(d);
    if decoded != payload {
        eprintln!("ROUNDTRIP MISMATCH");
        let first = decoded.iter().zip(payload.iter()).position(|(a, b)| a != b);
        eprintln!("first diff at: {:?}", first);
        return Ok(ExitCode::FAILURE);
    }
    eprintln!("roundtrip OK");
    decoded.resize(payload.len(), 0);

    // Compress benchmark
    let start = Instant::now();
    let mut total_compressed = 0usize;
    for _ in 0..iterations {
        let n = ZSTD_compress(&mut compressed, &payload, level);
        if ERR_isError(n) {
            eprintln!("compress err: {}", ERR_getErrorName(n));
            return Ok(ExitCode::FAILURE);
        }
        total_compressed = n;
    }
    if total_compressed == 0 {
        eprintln!("compress err: produced empty frame");
        return Ok(ExitCode::FAILURE);
    }
    let elapsed = start.elapsed();
    // Total throughput may exceed a 32-bit byte counter.
    let megabytes = payload.len() as f64 * iterations as f64 / 1_000_000.0;
    let compress_speed = megabytes / elapsed.as_secs_f64();
    let ratio = payload.len() as f64 / total_compressed as f64;
    eprintln!(
        "compress L{}: {} -> {} ({:.2}x) | {:.1} MB/s",
        level,
        payload.len(),
        total_compressed,
        ratio,
        compress_speed
    );

    let d = ZSTD_decompress(&mut decoded, &compressed[..total_compressed]);
    if ERR_isError(d) {
        eprintln!("decompress err: {}", ERR_getErrorName(d));
        return Ok(ExitCode::FAILURE);
    }
    if d != payload.len() || decoded[..d] != payload {
        eprintln!(
            "decompress mismatch: decoded {} bytes, expected {}",
            d,
            payload.len()
        );
        return Ok(ExitCode::FAILURE);
    }

    // Decompress benchmark
    let start = Instant::now();
    for _ in 0..iterations {
        let d = ZSTD_decompress(&mut decoded, &compressed[..total_compressed]);
        if ERR_isError(d) {
            eprintln!("decompress err: {}", ERR_getErrorName(d));
            return Ok(ExitCode::FAILURE);
        }
        if d != payload.len() {
            eprintln!(
                "decompress size mismatch: decoded {} bytes, expected {}",
                d,
                payload.len()
            );
            return Ok(ExitCode::FAILURE);
        }
    }
    let elapsed = start.elapsed();
    if decoded != payload {
        let first = decoded.iter().zip(payload.iter()).position(|(a, b)| a != b);
        eprintln!("decompress mismatch after benchmark at: {:?}", first);
        return Ok(ExitCode::FAILURE);
    }
    let decompress_speed = megabytes / elapsed.as_secs_f64();
    eprintln!("decompress: {:.1} MB/s", decompress_speed);
    Ok(ExitCode::SUCCESS)
}
