# zstd-pure-rs

A pure-Rust port of the [Zstandard (`zstd`)](https://github.com/facebook/zstd) compression library

**Beware that translation is immature technology. Check that this crate works on your data to avoid data loss**

* 2027-01-01: 0.4.1. Fixed silent corruption of inputs above 4 GiB compressed in one call, at most levels (0.2.0 to 0.4.0; streaming is not affected). Output beyond the first 4 GiB was wrong; such data has to be compressed again
* 2026-12-31: 0.4.0. Synced with upstream zstd v1.6.0 plus later security fixes. Many soundness, panic and parity fixes. Remaining gaps in `docs/PARITY_STATUS.md`
  * Breaking since 0.2.0, the version on crates.io before 0.4.0: only the `prelude`, `common::{error, xxhash, zstd_common}` and `dict_builder` are public. Code that used internals, such as the fields of `ZSTD_DCtx`, can use `ZSTD_decompressStream`: it follows upstream now and does not keep whole frames in memory
  * Breaking since the tag v0.3.0, which was not published on crates.io: `ZSTD_copyCCtx`/`ZSTD_copyDCtx` removed, `ZSTD_initStaticCDict`/`ZSTD_initStaticDDict` take upstream's arguments
* 2026-10-07: Fixes for streaming. New 0.2.0 version due to API change
* 2026-08-01: CI added
* 2026-06-20: reached single thread parity again
* 2026-06-19: Renewed attempt at getting speed up to original code. bugs created and fixed in the process
* 2026-06-15: Getting closer to being a trustworthy but more testing needed
* 2026-06-02: Big audit
* 2026-04-27: Tested locally for core compression/decompression behavior. Treat performance and parity notes as status snapshots, not guarantees.
* Not included: the old formats v0.1 to v0.7, and in the program `-r`, `--output-dir-flat`, `--output-dir-mirror`, `--filelist`, `--patch-from`, `-l`, `--train` and benchmarks (ZSTD-D012 and D013 in [DEVIATIONS.md](DEVIATIONS.md)). Contact if you need them

## This is an LLM-mediated faithful translation, not the original code

* You can [see how we approach translations here](https://github.com/henriksson-lab/rustification)
* In short, we mostly agree with [this manifesto](https://rewrites.bio/)
* **Check the original GitHub pages for information about the package**. This README is kept sparse on purpose. It is not meant to be the primary source of information.
* Translations are not endorsed by the original authors unless otherwise noted. **Do not send bug
  reports to the original developers**. Use the Rust translation GitHub issues page instead.
* If this is scientific code and you use it for your research:
  * Please cite the original authors
  * Behavior is not guaranteed to be the same as the original version. Be sure to specify the git commit hash of the Rust translation
  * If you like our translations, feel free to also cite [our preprint](https://doi.org/10.48550/arXiv.2608.13029)

## Status

Usable for core compression and decompression, with ongoing CLI/API parity work. Focused local tests exercise all positive compression levels, and the CLI integration suite checks representative upstream `zstd -d` compatibility when `zstd` is available on `PATH`; this is compatibility evidence, not a performance guarantee.

Features working:

- One-shot compression: `ZSTD_compress(level)`, `ZSTD_compressCCtx`, `ZSTD_compressBound`.
- One-shot decompression: `ZSTD_decompress`, `ZSTD_decompressDCtx`, `ZSTD_findFrameCompressedSize`, `ZSTD_getFrameContentSize`.
- Raw-content dictionaries: `ZSTD_compress_usingDict` / `ZSTD_decompress_usingDict` + CDict/DDict wrappers.
- Buffered streaming compatibility wrappers: `ZSTD_initCStream` / `ZSTD_compressStream` / `ZSTD_endStream`, unified `ZSTD_compressStream2` + `ZSTD_EndDirective`, symmetric decompression, `ZSTD_CCtx_setPledgedSrcSize`, dict variants (`ZSTD_initCStream_usingDict` + `ZSTD_initDStream_usingDict`). Multithreaded compression feeds the translated zstdmt scheduler incrementally when `ZSTD_c_nbWorkers > 0`, also with dictionaries.
- Parametric API: `ZSTD_cParameter` / `ZSTD_dParameter` + `ZSTD_CCtx_setParameter` / `ZSTD_DCtx_setParameter`, reset directives, parameter-bounds queries (`ZSTD_cParam_getBounds` / `ZSTD_dParam_getBounds`).
- Memory estimation: `ZSTD_estimateCCtxSize{,_usingCParams}`, `ZSTD_estimateDCtxSize`, `ZSTD_estimateDStreamSize{,_fromFrame}`, `ZSTD_sizeof_CCtx` / `ZSTD_sizeof_DCtx`.
- Frame parameters: content-size flag, XXH64 checksum trailer, multi-block frames crossing the 128 KB boundary.
- Strategies 1–9 (fast, dfast, greedy, lazy, lazy2, btlazy2, btopt, btultra, btultra2), including no-dict, ext-dict, dict-match-state, row-hash, and LDM-assisted optimal-parser paths.
- CLI (`cargo build --release --features cli`) with `-d/-c/-f/-q/-v/-o/-D/-T/--threads/--auto-threads/--single-thread/--jobsize/-B/--zstd=overlapLog=/--zstd=ovlog=/--check/--no-check/--magicless` flags, row matching controls (`--row-match-finder` and `--no-row-match-finder`), last-wins level selection with flags such as `-1`, `-19`, and `--fast=10`, buffered stdin/stdout support, file-argument handling with `.zst`/`.zstd` extension inference and unknown-suffix rejection unless `-c`/`-o` is explicit, last-wins `-c`/`-o` and `--check`/`--no-check` handling, decode-side checksum validation when present, decode-side `--no-check`, `-d -c -f` stdout pass-through for unrecognized input, and concatenated output for multiple inputs with `-f -o`.

The main v1.6 `zstd.h` `ZSTD_` entry points and many experimental helpers, including translated helpers such as `ZSTD_compressSequencesAndLiterals`, are surfaced through `zstd_pure_rs::prelude::*`, but lower-level `HUF_` and `FSE_` helpers remain in their module namespaces unless explicitly re-exported there. Some parameter IDs and edge APIs remain intentionally unsupported and return the matching error codes. The current C→Rust function-name coverage backlog is closed for both compression and decompression under `code-complexity-comparator`; remaining gaps are mostly verification breadth, performance/shape differences from safe scalar factoring, unsupported parameter variants, and CLI flag completeness. Magic-prefix dictionary entropy **decode** is live via `ZSTD_DCtx_loadDictionary` / `ZSTD_decompress_insertDictionary` / `ZSTD_loadDEntropy`, and DDict full-dictionary entropy is copied into DCtx state when attached. The full C → Rust function mapping lives in `FUNCTIONS.md`.

Run `cargo test --features cli` for library, binary, integration, and documentation tests. The CLI suite covers file/stdin/stdout behavior, cross-compatibility cases that use the vendored `zstd/programs/zstd` binary when available, boundary-size and multi-block regressions, end-to-end `--magicless` roundtrips, last-wins `-c`/`-o` and `--check`/`--no-check`, `-N` and clustered level flags, decode-side `--no-check`, no-suffix output rejection before decode, attached `-Ddict` rejection, `-d -c -f` stdout pass-through for unrecognized input, multithreaded `-T1`/`-T2` file roundtrips, hidden MT `--jobsize`/`-B` and `--zstd=overlapLog`/`--zstd=ovlog` parsing, and concatenated output for multiple inputs with `-f -o`.

## Local benchmark snapshot

Measured 2026-12-25 at the 0.3.0 tree on Linux 6.8 x86_64 (Intel Xeon Gold 6138, 40 cores, shared and loaded host), `rustc 1.98.1`. The Rust CLI is a generic release build from `cargo build --release --features cli,mt` (no `-C target-cpu=native`). The comparator is the upstream CLI built with `gcc -O3` from the vendored sources (`zstd/`, upstream v1.6.0), multithreading enabled, legacy formats disabled. Input is `silesia.tar`: the 12 files of the public Silesia corpus in one tar, 211,957,760 bytes.

Compression commands were `zstd --single-thread -LEVEL --no-check -f -q silesia.tar -o out.zst` (`--fast=N` for negative levels, `--ultra` for 20-22), and the same with `-T5` instead of `--single-thread` for the multi-threaded table. Times are GNU `/usr/bin/time` user CPU seconds from one run each, since wall-clock time on this host is noisy. `Rust/upstream CPU time` is Rust user time divided by upstream user time, so `1.20x` means Rust used 20% more CPU and values below `1.00x` mean Rust used less. `Byte-identical` compares the two compressed files with `cmp`. This is a local snapshot, not a guarantee.

Single-threaded: every level produces byte-identical output.

| Level | Rust user | Upstream user | Rust/upstream CPU time | Rust RSS | Upstream RSS | Compressed size | Byte-identical |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| --fast=5 | 0.66 s | 0.55 s | 1.20x | 4.4 MiB | 3.1 MiB | 102976813 | ok |
| --fast=1 | 0.83 s | 0.72 s | 1.15x | 4.4 MiB | 3.1 MiB | 86923251 | ok |
| 1 | 0.96 s | 0.97 s | 0.99x | 4.4 MiB | 3.1 MiB | 73206137 | ok |
| 2 | 1.20 s | 1.03 s | 1.17x | 5.3 MiB | 3.8 MiB | 69316914 | ok |
| 3 | 1.90 s | 1.40 s | 1.36x | 6.9 MiB | 5.3 MiB | 66499346 | ok |
| 4 | 2.23 s | 1.83 s | 1.22x | 8.1 MiB | 6.6 MiB | 65321116 | ok |
| 5 | 3.48 s | 2.84 s | 1.23x | 8.4 MiB | 7.2 MiB | 62908288 | ok |
| 6 | 4.47 s | 3.81 s | 1.17x | 8.4 MiB | 7.2 MiB | 61405271 | ok |
| 7 | 5.55 s | 4.59 s | 1.21x | 10.9 MiB | 10.0 MiB | 60415654 | ok |
| 8 | 6.60 s | 5.48 s | 1.20x | 11.2 MiB | 10.0 MiB | 59884061 | ok |
| 9 | 7.30 s | 5.43 s | 1.34x | 18.1 MiB | 16.6 MiB | 59249246 | ok |
| 10 | 10.33 s | 8.40 s | 1.23x | 27.8 MiB | 26.6 MiB | 58551583 | ok |
| 11 | 14.77 s | 11.95 s | 1.24x | 27.8 MiB | 26.9 MiB | 58139480 | ok |
| 12 | 16.83 s | 12.65 s | 1.33x | 47.8 MiB | 46.6 MiB | 58084313 | ok |
| 13 | 26.61 s | 23.03 s | 1.16x | 40.3 MiB | 38.4 MiB | 57862991 | ok |
| 14 | 30.96 s | 31.55 s | 0.98x | 56.2 MiB | 54.7 MiB | 57452809 | ok |
| 15 | 44.44 s | 39.73 s | 1.12x | 71.9 MiB | 70.3 MiB | 57046461 | ok |
| 16 | 62.86 s | 54.75 s | 1.15x | 41.2 MiB | 38.8 MiB | 55289154 | ok |
| 17 | 74.89 s | 71.49 s | 1.05x | 61.6 MiB | 58.8 MiB | 54231529 | ok |
| 18 | 96.11 s | 88.59 s | 1.08x | 62.2 MiB | 59.1 MiB | 53313270 | ok |
| 19 | 126.50 s | 116.30 s | 1.09x | 94.4 MiB | 90.6 MiB | 52866342 | ok |
| 20 | 130.60 s | 113.45 s | 1.15x | 198.4 MiB | 195.3 MiB | 52444195 | ok |
| 21 | 152.81 s | 133.30 s | 1.15x | 389.7 MiB | 386.9 MiB | 52336813 | ok |
| 22 | 185.06 s | 161.84 s | 1.14x | 837.2 MiB | 834.4 MiB | 52306730 | ok |

Multi-threaded, `-T5`: every level is byte-identical here too. MT output depends on the job layout, which follows upstream.

| Level | Rust user | Upstream user | Rust/upstream CPU time | Rust RSS | Upstream RSS | Compressed size | Byte-identical |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| --fast=5 | 0.75 s | 0.63 s | 1.19x | 32.8 MiB | 31.9 MiB | 103075928 | ok |
| --fast=1 | 0.91 s | 0.88 s | 1.03x | 33.8 MiB | 30.6 MiB | 86952463 | ok |
| 1 | 1.12 s | 0.87 s | 1.29x | 30.9 MiB | 29.1 MiB | 73292816 | ok |
| 2 | 1.23 s | 1.01 s | 1.22x | 55.6 MiB | 52.8 MiB | 69414817 | ok |
| 3 | 1.86 s | 1.50 s | 1.24x | 97.5 MiB | 95.0 MiB | 66217815 | ok |
| 4 | 2.19 s | 1.76 s | 1.24x | 107.8 MiB | 98.8 MiB | 65074132 | ok |
| 5 | 3.08 s | 2.81 s | 1.10x | 110.9 MiB | 103.4 MiB | 62847252 | ok |
| 6 | 4.06 s | 3.69 s | 1.10x | 107.5 MiB | 105.0 MiB | 61350598 | ok |
| 7 | 4.56 s | 4.41 s | 1.03x | 126.2 MiB | 115.3 MiB | 60416655 | ok |
| 8 | 5.81 s | 5.68 s | 1.02x | 126.2 MiB | 116.9 MiB | 59816907 | ok |
| 9 | 6.83 s | 6.31 s | 1.08x | 225.0 MiB | 217.8 MiB | 59179381 | ok |
| 10 | 8.58 s | 8.55 s | 1.00x | 285.3 MiB | 271.6 MiB | 58498052 | ok |
| 11 | 12.29 s | 12.32 s | 1.00x | 285.0 MiB | 270.9 MiB | 58091683 | ok |
| 12 | 14.00 s | 12.91 s | 1.08x | 404.7 MiB | 370.9 MiB | 58039954 | ok |
| 13 | 29.93 s | 27.89 s | 1.07x | 356.2 MiB | 330.9 MiB | 57800740 | ok |
| 14 | 37.88 s | 36.11 s | 1.05x | 451.9 MiB | 409.4 MiB | 57396493 | ok |
| 15 | 48.63 s | 44.01 s | 1.10x | 546.6 MiB | 488.1 MiB | 57031267 | ok |
| 16 | 70.01 s | 63.05 s | 1.11x | 360.9 MiB | 327.5 MiB | 55305207 | ok |
| 17 | 84.99 s | 80.05 s | 1.06x | 546.2 MiB | 495.9 MiB | 54232840 | ok |
| 18 | 119.01 s | 133.64 s | 0.89x | 501.2 MiB | 492.2 MiB | 53315320 | ok |
| 19 | 148.07 s | 162.82 s | 0.91x | 660.0 MiB | 650.0 MiB | 52841355 | ok |
| 20 | 157.01 s | 131.37 s | 1.20x | 580.0 MiB | 575.3 MiB | 52421610 | ok |
| 21 | 144.91 s | 131.68 s | 1.10x | 576.9 MiB | 575.0 MiB | 52310270 | ok |
| 22 | 157.94 s | 148.07 s | 1.07x | 1153.4 MiB | 968.1 MiB | 52290240 | ok |

Level 22 with `-T5` enables long-distance matching. Before this snapshot it took 314 s of user and 250 s of system time on this input, because each block copied the job's whole LDM sequence store. Rust still uses about 185 MiB more peak memory there than upstream.

Decompression of the upstream-compressed files (`zstd -d -f -q FILE -o /dev/null`), best wall time of 5 runs, MB/s of decompressed output. Each run takes only 0.24-0.40 s, so these numbers are rough.

| Level of input | Rust | Upstream | Rust/upstream speed |
| ---: | ---: | ---: | ---: |
| 1 | 731 MB/s | 883 MB/s | 0.83x |
| 3 | 662 MB/s | 707 MB/s | 0.94x |
| 9 | 623 MB/s | 757 MB/s | 0.82x |
| 19 | 530 MB/s | 662 MB/s | 0.80x |

## Goals

- **Bitwise-identical output** to the upstream C library for the same inputs and parameters. This is the hard constraint — reproduction takes priority over speed.
- **Pure Rust**, no `unsafe` FFI to the upstream C code. The crate still contains a small amount of in-tree `unsafe` (~480 blocks across 28 files, mostly unchecked indexing and pointer arithmetic in the matchers, entropy coders and block decoder, all behind crate-private APIs). Driving this number toward zero is a goal but not a hard requirement.
- Optional CLI (`zstd` binary) behind the `cli` feature.
- Keep one-to-one C-function → Rust-function mapping where possible, so that code-complexity-comparator stays useful throughout.

## Non-goals (at least initially)

- The zlib-compat shim (`zlibWrapper/`) — out of scope.
- `contrib/` (pzstd, seekable format, linux kernel integration, etc.) — out of scope.

## Building

```sh
cargo build --release
cargo build --release --features cli
cargo build --release --features mt
cargo test
```

## Library Use

Add the crate and import the prelude:

```rust
use zstd_pure_rs::prelude::*;

let src = b"data to compress".to_vec();

let mut compressed = vec![0u8; ZSTD_compressBound(src.len())];
let c_size = ZSTD_compress(&mut compressed, &src, 3);
assert!(!ERR_isError(c_size), "compress failed: {}", ERR_getErrorName(c_size));
compressed.truncate(c_size);

let mut decoded = vec![0u8; src.len()];
let d_size = ZSTD_decompress(&mut decoded, &compressed);
assert!(!ERR_isError(d_size), "decompress failed: {}", ERR_getErrorName(d_size));
decoded.truncate(d_size);

assert_eq!(decoded, src);
```

Raw-content dictionaries use explicit contexts:

```rust
use zstd_pure_rs::prelude::*;

let dict = b"common words and prefixes ".to_vec();
let src = b"common words and prefixes plus message payload".to_vec();

let mut cctx = ZSTD_createCCtx().expect("compression context");
let mut compressed = vec![0u8; ZSTD_compressBound(src.len())];
let c_size = ZSTD_compress_usingDict(&mut cctx, &mut compressed, &src, &dict, 3);
assert!(!ERR_isError(c_size));
compressed.truncate(c_size);

let mut dctx = ZSTD_createDCtx();
let mut decoded = vec![0u8; src.len() + 64];
let d_size = ZSTD_decompress_usingDict(&mut dctx, &mut decoded, &compressed, &dict);
assert!(!ERR_isError(d_size));
assert_eq!(&decoded[..d_size], &src[..]);
```

### Public API and divergences from upstream (since 0.3.0)

Everything users need is in `zstd_pure_rs::prelude`: the `zstd.h` stable and
experimental API, `zdict.h`, error helpers and a few Rust-only extensions
(`ZSTD_decompressContinue_into_history`, `ZSTD_findFrameSizeInfo`,
`ZSTD_DDict_dictContent`). `zstd_pure_rs::common::{error, xxhash, zstd_common}`
and `zstd_pure_rs::dict_builder` stay public too. All other modules, and the
fields of `ZSTD_CCtx` / `ZSTD_DCtx` / `ZSTD_CDict` / `ZSTD_CCtx_params`, are
crate-private. Upstream treats those as internal (`huf.h`, `fse.h`,
`zstd_internal.h`), and their fast paths rely on invariants that only
the public entry points establish.

Deliberate divergences, made for soundness:

- `ZSTD_createDDict_byReference` / `ZSTD_dlm_byRef` copy the dictionary,
  because `ZSTD_DDict` has no lifetime parameter.
- `ZSTD_customMem` is validated and stored but the allocator callbacks are not
  invoked. Contexts are ordinary `Box`es that callers may drop directly.
- `ZSTD_decompressDCtx` takes upstream's `(dctx, dst, src)`.
- `ZSTD_decompressStream` now follows upstream exactly: at most one frame per
  call (returns 0 at each frame boundary with the input position on it), the
  frame's last input byte is held back until its output is flushed, and the
  return value is upstream's next-input hint. Callers must keep presenting
  the remaining input until it returns 0 *and* all input is consumed. A call
  with empty input still drains buffered output, but cannot release the
  held-back byte.

For performance measurements:

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

## License

Same as the original code, [BSD-3-Clause](LICENSE)

## Citing

Please cite the [original software](https://github.com/facebook/zstd).

If you use our translation, we recommend that you also cite the precise version you use. If you link to [crates.io](http://crates.io), you can cite the version number;
but if you link to our Git repository, for reproducibility, it is better that you provide the URL to the repository and the git hash (Github lists it high up on the page as 7 letters, under the Code button, e.g. '21751cd')

In addition, we appreciate if you cite the paper below describing the translation approach. If for some reason you struggle with journal citation limits, please prioritizing citing the original software over our translation paper.

> Johan Henriksson. Static analysis-guided agentic AI translation enables Rust as a full stack bioinformatics language. arXiv:2608.13029, 2026. https://doi.org/10.48550/arXiv.2608.13029
