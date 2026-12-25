# Round 10 compression safety notes

These notes summarize the contracts used by the changed code in
`src/compress` and `src/dict_builder`. The local safety comments record
the bounds and ownership requirements at individual calls.

## I1. Hash table entries and segment boundaries

The external dictionary fast matchers use a window index to select a
candidate in the dictionary or the prefix. Each candidate that passes
the low-limit check must have at least `HASH_READ_SIZE` (8) readable
bytes **within that segment**. The fast matcher includes the index at
`dictStartIndex`. The double-fast matcher requires a strictly greater
index and applies the rule to both the hash and chain tables.

- The table fills and matchers insert positions no later than eight
  bytes before the end of the segment.
- When a prefix becomes an external dictionary, its end becomes
  `dictLimit`. The block view must retain that end when slicing the
  dictionary. Window corrections must preserve the relative positions
  of retained entries and discard obsolete entries.
- Sizing the tables for the hash width protects the lookup itself.
  I1 protects the subsequent read at the position stored in the table.
  Keep both checks in mind when changing table initialization or reuse.

See the safety contracts on `ZSTD_compressBlock_fast_extDict_generic_mls`
and `ZSTD_compressBlock_doubleFast_extDict_generic`. The public API tests
in `tests/audit_round10_unsafe_compress.rs` exercise changes of input
buffer, tiny dictionaries, attached dictionaries and small windows.

## Other contracts

- Match counting checks the starting positions before doing arithmetic.
  Row matching uses bounded slices and keeps dictionary ownership alive
  while reading candidates.
- Sequence encoding checks the sequence count, code slice lengths and
  alphabet bounds before indexing the entropy tables. The Huffman loop
  checks its source size. Internal contract violations can trigger
  assertions. Public callers must validate inputs before reaching them.
- Raw workspace writes require a live, writable arena. The Rust contexts
  use owned vectors for their tables.
- Multithreaded jobs borrow ranges from the context until completion.
  The owner must join readers before releasing or reusing storage.
  A queued box transfers exactly once to a worker, or returns to the
  submitting thread if the pool rejects the task. The worker tests cover
  ring reuse, panic recovery and joins from a Rayon pool thread.
- fastCover uses zero-filled allocations for frequency tables. The
  element type must accept an all-zero representation. The allocation
  and the resulting vector use the same element count and layout.
  The suffix sorter documents its raw pointer ranges in `divsufsort.rs`.

## Regression checks

Run the internal boundary tests with `cargo test --all-features --lib r10_`
and the integration suites with
`cargo test --all-features --test 'audit_round10_*'`. For a focused
interpreter run use `cargo +nightly miri test --lib r10_`.

## Reproducing the architecture fixtures

The generator uses the vendored Zstandard 1.6.0 sources. Rebuild the
static library before comparing the files. An older archive can produce
different COVER and fastCover dictionaries and frames.

```sh
set -e
work=$(mktemp -d)
cp -R zstd/lib "$work/lib"
make -B -C "$work/lib" libzstd.a
cc -I"$work/lib" tests/fixtures/arch/gen.c "$work/lib/libzstd.a" -pthread -o "$work/gen"
mkdir "$work/frames"
"$work/gen" "$work/frames"
diff -qr --exclude=gen.c tests/fixtures/arch "$work/frames"
```
