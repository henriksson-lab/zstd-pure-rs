/* Upstream reads uninitialized heap in a few places (see "uninitialized" in
 * docs/PARITY_STATUS.md), so its output can depend on what earlier frees left
 * in the heap; in a multi-threaded harness run that is not reproducible.
 * With zstd_parity_zero_alloc set, upstream's allocations are zeroed, which
 * is the state the Rust port reproduces. Off by default (benchmarks). */
#include <stdlib.h>

int zstd_parity_zero_alloc = 0;

void* zstd_parity_malloc(size_t size)
{
    return zstd_parity_zero_alloc ? calloc(1, size) : malloc(size);
}
