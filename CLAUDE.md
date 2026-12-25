# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project shape

LLM-mediated pure-Rust port of the upstream Zstandard (`zstd`) C library (~29k LOC). The vendored upstream sources live under `zstd/` (Facebook's `zstd` repo, kept in-tree so tests/comparators can reference it directly — never edit them). Our crate name is `zstd-pure-rs`; the library exports as `zstd_pure_rs`.

The hard constraint is **bitwise-identical output parity** with upstream C for the same inputs and parameters. Performance is secondary; faithful reproduction (including bug-for-bug behavior) is primary. The library has ~480 `unsafe` blocks across 28 files. Most are unchecked indexing and pointer arithmetic in the matchers, entropy coders and block decoder, kept for performance. They are sound only because their callers are crate-private and the public entry points validate input. New code should justify any added `unsafe` and prefer safe equivalents where possible.

## Common commands

```sh
cargo build --release                       # library only
cargo build --release --features cli        # builds the `zstd` binary (src/bin/zstd.rs)
cargo build --release --features mt         # multi-threaded compression
cargo test                                  # ~1090 lib unit tests + integration
cargo test --features mt                    # ~1120 unit tests (adds MT path)
cargo test --test upstream_golden           # cross-check against upstream `zstd` binary on $PATH
RUSTFLAGS="-C target-cpu=native" cargo build --release
cargo test <name_substring>                 # run a single test by substring
```

Differential checks against the vendored upstream C library (separate cargo workspaces, not part of the published crate):

```sh
cd tools/parity && cargo run --release -- parity [filter]   # compressed bytes + decoder call traces vs upstream (~1 h for all)
cd tools/parity && cargo run --release -- decparams         # decoder parameters vs upstream
cd tools/parity && cargo build --profile perf && ./target/perf/zstd-parity bench --check BENCH_BASELINE.txt   # speed regression check
cd fuzz && cargo +nightly fuzz run -O decompress            # also: roundtrip (ASan, differential vs upstream)
```

When a test's expected value is in doubt, check upstream's actual behaviour with a small C program against `zstd/lib` (or the parity tool) rather than trusting the test. Status and remaining gaps: `docs/PARITY_STATUS.md`.

`tests/large_corpus_parity.rs` is env-driven — set `ZSTD_PURE_RS_SILESIA` (and similar) to a corpus path to opt in. `tests/upstream_golden.rs` and `tests/cli_roundtrip.rs` skip cleanly when the upstream `zstd` binary isn't on `$PATH`.

## Source layout

- `src/common/` — shared primitives (`bits`, `mem`, `error`, `xxhash`, `bitstream`, `entropy_common`, `fse_decompress`, `pool`, `threading`, `zstd_common`, `zstd_internal`, `debug`). Mirrors `zstd/lib/common/`.
- `src/compress/` — encoder. Hot files: `zstd_compress.rs` (orchestration), `zstd_fast.rs` / `zstd_double_fast.rs` / `zstd_lazy.rs` / `zstd_opt.rs` / `zstd_ldm.rs` (matchers), `match_state.rs`, `seq_store.rs`, `zstd_compress_literals.rs`, `zstd_compress_sequences.rs`, `zstd_compress_superblock.rs`, `huf_compress.rs` / `fse_compress.rs`, `zstdmt_compress.rs` (MT). Mirrors `zstd/lib/compress/`.
- `src/decompress/` — `zstd_decompress.rs`, `zstd_decompress_block.rs`, `huf_decompress.rs`, `zstd_ddict.rs`. Mirrors `zstd/lib/decompress/`.
- `src/bin/zstd.rs` — CLI behind `cli` feature.
- `src/lib.rs` — module roots, crate-wide `#![allow(...)]` lints, and `prelude` re-exports of the public C-style API.

## Translation rules

- **One C function ↔ one Rust function.** Same names, same signatures, same control flow where feasible. This keeps `code-complexity-comparator` (`ccc-rs`) meaningful.
- The C→Rust mapping is human-readable in `FUNCTIONS.md` and machine-readable in `ccc_mapping.toml`. Update **both** when porting a function. `TODO.md` is the live what's-left tracker — Phase 2 backlog is closed; remaining items are verification/perf.
- Function names intentionally violate Rust style (`ZSTD_compress`, `HUF_*`, etc.). The crate-wide allows in `src/lib.rs` (`non_snake_case`, `non_upper_case_globals`, `clippy::collapsible_if`, `clippy::needless_return`, etc.) exist specifically to keep upstream shape; **don't reformat to idiomatic Rust** at the cost of diverging from C.
- **Don't fake-port branches.** If a function has `_dictMatchState` / `_extDict` / `_row` variants, port the real upstream logic. Forwarding to the no-dict counterpart silently hides coverage gaps — return `ERROR(GENERIC)` instead while a real port is pending.
- The CCC mapping deliberately excludes Rust-only helper variants (`_withOpStart`, `_with_history`, `_with_prefix`, `_probe`, `_framed`) and private helpers — see header of `ccc_mapping.toml`.
- Don't add new `unsafe` without a concrete reason; new ports should prefer safe equivalents. Never expose a function containing unchecked access as `pub` outside the crate. Internal modules are `pub(crate)`, and only the prelude surface is public (see Public API).

## Working cadence

- Batch 3–5 function ports before running `cargo test` / `cargo clippy`. Don't verify after every single port.
- Prefer porting real stubs over writing one guardrail unit test per tick — the Phase 3 real-data parity gates (`upstream_golden`, `large_corpus_parity`, `cli_roundtrip`, `fixtures_roundtrip`, `deep_comparator`) are the authoritative correctness signal, not micro-pinning tests.
- After major matcher branch ports, re-run `code-complexity-comparator` (`ccc-rs compare … --mapping ccc_mapping.toml`) to keep the "largest semantic gaps" list current. Refresh inputs are `ccc_current_zstd_compress_{c,rust}.json` and `ccc_current_zstd_opt_{c,rust}.json`.

## Public API

Since 0.3.0 the public surface is deliberately small (GH #3): `zstd_pure_rs::prelude::*` (zstd.h + zdict.h + error helpers + a few Rust-only extensions), crate-root re-exports, `common::{error, xxhash, zstd_common}` and `dict_builder`. `compress`/`decompress` and the other `common` modules are `pub(crate)`. Context structs (`ZSTD_CCtx`, `ZSTD_DCtx`, `ZSTD_CDict`, `ZSTD_CCtx_params`) have `pub(crate)` fields. Adding something to the prelude means committing to keep it sound for arbitrary safe-code input. `#![allow(dead_code)]` is crate-wide because faithful ports keep unreached upstream functions.

Soundness-driven divergences: by-reference DDicts copy (GH #2), `ZSTD_customMem` is stored but never invoked, `ZSTD_decompressDCtx` has the upstream 3-arg signature (the stateful body is `ZSTD_decompressDCtx_withState`).
