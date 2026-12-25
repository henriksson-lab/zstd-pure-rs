//! Dictionary-trainer benchmark harness (behind the `cli` feature).
//! Usage: `train <default|legacy|cover|fastcover> <maxDict> <out.dict> <file...>`
use clap::{Parser, ValueEnum};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;
use zstd_pure_rs::prelude::*;

#[derive(Clone, Copy, ValueEnum)]
enum Mode {
    Default,
    Legacy,
    Cover,
    Fastcover,
}

#[derive(Parser)]
struct Args {
    mode: Mode,
    maxdict: usize,
    out: PathBuf,
    #[arg(required = true)]
    files: Vec<PathBuf>,
}

fn main() -> ExitCode {
    match train(Args::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("train: {message}");
            ExitCode::FAILURE
        }
    }
}

fn train(
    Args {
        mode,
        maxdict,
        out,
        files,
    }: Args,
) -> Result<(), String> {
    let mut samples = Vec::new();
    let mut sizes = Vec::new();
    for f in &files {
        let d = std::fs::read(f).map_err(|e| format!("read {}: {e}", f.display()))?;
        sizes.push(d.len());
        samples.extend_from_slice(&d);
    }
    let nb = sizes.len() as u32;
    let mut dict = Vec::new();
    dict.try_reserve_exact(maxdict).map_err(|e| format!("maxdict {maxdict}: {e}"))?;
    dict.resize(maxdict, 0);
    let t = Instant::now();
    let n = match mode {
        Mode::Default => ZDICT_trainFromBuffer(&mut dict, maxdict, &samples, &sizes, nb),
        Mode::Legacy => ZDICT_trainFromBuffer_legacy(
            &mut dict,
            maxdict,
            &samples,
            &sizes,
            nb,
            ZDICT_legacy_params_t::default(),
        ),
        Mode::Cover => {
            let mut p = ZDICT_cover_params_t::default();
            p.k = 512;
            p.d = 8;
            p.steps = 4;
            ZDICT_optimizeTrainFromBuffer_cover(&mut dict, maxdict, &samples, &sizes, nb, &mut p)
        }
        Mode::Fastcover => {
            let mut p = ZDICT_fastCover_params_t::default();
            p.k = 512;
            p.d = 8;
            p.steps = 4;
            ZDICT_optimizeTrainFromBuffer_fastCover(
                &mut dict, maxdict, &samples, &sizes, nb, &mut p,
            )
        }
    };
    eprintln!("train_elapsed_ms={}", t.elapsed().as_millis());
    if ERR_isError(n) {
        return Err(format!("{} ({n:#x})", ZDICT_getErrorName(n)));
    }
    std::fs::write(&out, &dict[..n]).map_err(|e| format!("write {}: {e}", out.display()))
}
