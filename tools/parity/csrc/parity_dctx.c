/* Peeks at upstream's ZSTD_DCtx internals for the dapiseq misuse mode
 * (DAPISEQ_MISUSE=1, see README.md and docs/PARITY_STATUS.md).
 *
 * While ZSTD_decompressStream loads a skippable frame (stage
 * ZSTDds_skipFrame, streamStage zdss_load) it counts the skipped bytes in
 * zds->inPos without copying them, so inPos can exceed inBuffSize. If a
 * bufferless / block-level / one-shot call then runs ZSTD_decompressBegin
 * on the same context without a reset, dctx->stage is no longer
 * ZSTDds_skipFrame, and the next ZSTD_decompressStream copies input to
 * zds->inBuff + inPos: its bound check (toLoad > inBuffSize - inPos)
 * underflows and passes, so the copy writes past the buffer (heap
 * corruption). In valid usage this state cannot occur: inPos > inBuffSize
 * only while the stage is ZSTDds_skipFrame. */
#include "decompress/zstd_decompress_internal.h"

int zstd_parity_dstream_stale_skip_load(const ZSTD_DCtx* zds)
{
    return zds->streamStage != zdss_init
        && zds->inPos > zds->inBuffSize
        && zds->stage != ZSTDds_skipFrame;
}
