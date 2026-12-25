// Generates the C reference frames for tests/audit_round10_arch.rs.
#define ZSTD_STATIC_LINKING_ONLY
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "zstd.h"
#define ZDICT_STATIC_LINKING_ONLY
#include "zdict.h"

static size_t gen(unsigned char* out, size_t n, unsigned seed) {
    static const char* words[6] = {"lorem ", "ipsum ", "dolor ", "sit ", "amet, ", "zstd "};
    size_t len = 0;
    unsigned x = seed;
    while (len < n) {
        x = x * 1103515245u + 12345u;
        if ((x >> 28) == 0) {
            out[len++] = (unsigned char)(x >> 16);
        } else {
            const char* w = words[(x >> 16) % 6];
            size_t wl = strlen(w);
            for (size_t i = 0; i < wl && len < n; i++) out[len++] = (unsigned char)w[i];
        }
    }
    return n;
}

static void put(const char* dir, const char* name, const void* buf, size_t n) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE* f = fopen(path, "wb");
    fwrite(buf, 1, n, f);
    fclose(f);
}

#define CHECK(x) do { size_t _r = (x); if (ZSTD_isError(_r)) { fprintf(stderr, "%s: %s\n", #x, ZSTD_getErrorName(_r)); exit(1);} } while (0)

int main(int argc, char** argv) {
    const char* dir = argv[1];
    static unsigned char src[8192], dict[1024], dst[16384];
    gen(src, 6000, 7);
    gen(dict, 1024, 99);
    int levels[] = {-5, 1, 2, 3, 5, 6, 8, 13, 16, 19, 22};
    for (unsigned i = 0; i < sizeof levels / sizeof *levels; i++) {
        ZSTD_CCtx* c = ZSTD_createCCtx();
        CHECK(ZSTD_CCtx_setParameter(c, ZSTD_c_compressionLevel, levels[i]));
        CHECK(ZSTD_CCtx_setParameter(c, ZSTD_c_checksumFlag, 1));
        size_t n = ZSTD_compress2(c, dst, sizeof dst, src, 6000);
        CHECK(n);
        char name[64];
        snprintf(name, sizeof name, "l%d.zst", levels[i]);
        put(dir, name, dst, n);
        // Same level with the raw-content dictionary.
        CHECK(ZSTD_CCtx_reset(c, ZSTD_reset_session_and_parameters));
        CHECK(ZSTD_CCtx_setParameter(c, ZSTD_c_compressionLevel, levels[i]));
        CHECK(ZSTD_CCtx_loadDictionary(c, dict, sizeof dict));
        n = ZSTD_compress2(c, dst, sizeof dst, src, 6000);
        CHECK(n);
        snprintf(name, sizeof name, "l%d_dict.zst", levels[i]);
        put(dir, name, dst, n);
        ZSTD_freeCCtx(c);
    }
    // Row matcher forced on and off at greedy/lazy levels.
    for (int lvl = 5; lvl <= 6; lvl++) {
        for (int row = 1; row <= 2; row++) {
            ZSTD_CCtx* c = ZSTD_createCCtx();
            CHECK(ZSTD_CCtx_setParameter(c, ZSTD_c_compressionLevel, lvl));
            CHECK(ZSTD_CCtx_setParameter(c, ZSTD_c_useRowMatchFinder, row));
            size_t n = ZSTD_compress2(c, dst, sizeof dst, src, 6000);
            CHECK(n);
            char name[64];
            snprintf(name, sizeof name, "l%d_row%d.zst", lvl, row);
            put(dir, name, dst, n);
            ZSTD_freeCCtx(c);
        }
    }
    // Superblocks.
    {
        ZSTD_CCtx* c = ZSTD_createCCtx();
        CHECK(ZSTD_CCtx_setParameter(c, ZSTD_c_compressionLevel, 3));
        CHECK(ZSTD_CCtx_setParameter(c, ZSTD_c_targetCBlockSize, 1340));
        size_t n = ZSTD_compress2(c, dst, sizeof dst, src, 6000);
        CHECK(n);
        put(dir, "l3_superblock.zst", dst, n);
        ZSTD_freeCCtx(c);
    }
    // Dictionary training (fastCover, cover, legacy) on 20 samples of 200 bytes,
    // then compression with the fastCover dictionary.
    {
        static unsigned char samples[4000], tdict[1024];
        size_t sizes[20];
        gen(samples, 4000, 11);
        for (int i = 0; i < 20; i++) sizes[i] = 200;
        ZDICT_fastCover_params_t fp; memset(&fp, 0, sizeof fp);
        fp.k = 64; fp.d = 8; fp.f = 12; fp.accel = 1; fp.zParams.compressionLevel = 3;
        size_t n = ZDICT_trainFromBuffer_fastCover(tdict, sizeof tdict, samples, sizes, 20, fp);
        CHECK(n);
        put(dir, "dict_fastcover.bin", tdict, n);
        for (int lvl = 3; lvl <= 19; lvl += 16) {
            ZSTD_CCtx* c = ZSTD_createCCtx();
            CHECK(ZSTD_CCtx_setParameter(c, ZSTD_c_compressionLevel, lvl));
            CHECK(ZSTD_CCtx_loadDictionary(c, tdict, n));
            size_t m = ZSTD_compress2(c, dst, sizeof dst, src, 6000);
            CHECK(m);
            char name[64];
            snprintf(name, sizeof name, "l%d_fastcover.zst", lvl);
            put(dir, name, dst, m);
            ZSTD_freeCCtx(c);
        }
        ZDICT_cover_params_t cp; memset(&cp, 0, sizeof cp);
        cp.k = 64; cp.d = 8; cp.zParams.compressionLevel = 3;
        n = ZDICT_trainFromBuffer_cover(tdict, sizeof tdict, samples, sizes, 20, cp);
        CHECK(n);
        put(dir, "dict_cover.bin", tdict, n);
        ZDICT_legacy_params_t lp; memset(&lp, 0, sizeof lp);
        lp.zParams.compressionLevel = 3;
        n = ZDICT_trainFromBuffer_legacy(tdict, sizeof tdict, samples, sizes, 20, lp);
        CHECK(n);
        put(dir, "dict_legacy.bin", tdict, n);
    }
    // Long-distance matching.
    {
        ZSTD_CCtx* c = ZSTD_createCCtx();
        CHECK(ZSTD_CCtx_setParameter(c, ZSTD_c_compressionLevel, 3));
        CHECK(ZSTD_CCtx_setParameter(c, ZSTD_c_enableLongDistanceMatching, 1));
        size_t n = ZSTD_compress2(c, dst, sizeof dst, src, 6000);
        CHECK(n);
        put(dir, "l3_ldm.zst", dst, n);
        ZSTD_freeCCtx(c);
    }
    // Streaming in 1000-byte input chunks with 512-byte output steps (no
    // pledged size), level 3 and 19.
    for (int lvl = 3; lvl <= 19; lvl += 16) {
        ZSTD_CCtx* c = ZSTD_createCCtx();
        CHECK(ZSTD_CCtx_setParameter(c, ZSTD_c_compressionLevel, lvl));
        CHECK(ZSTD_CCtx_setParameter(c, ZSTD_c_checksumFlag, 1));
        size_t total = 0;
        for (size_t off = 0; off < 6000; off += 1000) {
            ZSTD_inBuffer in = {src + off, 1000, 0};
            ZSTD_EndDirective e = off + 1000 == 6000 ? ZSTD_e_end : ZSTD_e_continue;
            size_t r;
            do {
                ZSTD_outBuffer out = {dst + total, 512, 0};
                r = ZSTD_compressStream2(c, &out, &in, e);
                CHECK(r);
                total += out.pos;
            } while (e == ZSTD_e_end ? r != 0 : in.pos < in.size);
        }
        char name[64];
        snprintf(name, sizeof name, "l%d_stream.zst", lvl);
        put(dir, name, dst, total);
        ZSTD_freeCCtx(c);
    }
    put(dir, "dict.bin", dict, sizeof dict);
    return 0;
}
