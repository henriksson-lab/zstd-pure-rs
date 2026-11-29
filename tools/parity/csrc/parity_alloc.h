/* Force-included into every upstream source by build.rs: routes upstream's
 * ZSTD_malloc through zstd_parity_malloc (see parity_alloc.c). */
#ifndef ZSTD_PARITY_ALLOC_H
#define ZSTD_PARITY_ALLOC_H
#include <stddef.h>
#include <stdlib.h>
void* zstd_parity_malloc(size_t size);
#define ZSTD_DEPS_MALLOC
#define ZSTD_malloc(s) zstd_parity_malloc(s)
#define ZSTD_calloc(n, s) calloc((n), (s))
#define ZSTD_free(p) free((p))
#endif
