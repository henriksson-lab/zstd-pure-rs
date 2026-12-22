/* With zstd_parity_zero_alloc set, upstream's allocations are zeroed. Upstream
 * read uninitialized heap in ZSTD_rescaleFreqs before S86, which made its
 * output depend on what earlier frees left in the heap; capiseq zeroed it then.
 * Off by default; capiseq sets it with CAPISEQ_ZERO_HEAP=1. */
#include <stdlib.h>

int zstd_parity_zero_alloc = 0;

void* zstd_parity_malloc(size_t size)
{
    return zstd_parity_zero_alloc ? calloc(1, size) : malloc(size);
}
