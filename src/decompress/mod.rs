//! `lib/decompress/` translation.

pub(crate) mod huf_decompress;
pub(crate) mod zstd_ddict;
pub(crate) mod zstd_decompress;
pub(crate) mod zstd_decompress_block;

#[cfg(test)]
mod tests {
    use crate::prelude::{
        ZSTD_DCtx, ZSTD_DDict, ZSTD_createDDict, ZSTD_decompress, ZSTD_freeDDict,
        ZSTD_getFrameContentSize, ZSTD_isFrame, ZSTD_BLOCKHEADERSIZE,
    };

    #[test]
    fn decompress_module_reexports_public_api_surface() {
        let _dctx = ZSTD_DCtx::new();
        let ddict: Option<Box<ZSTD_DDict>> = ZSTD_createDDict(b"dict");
        assert_eq!(ZSTD_freeDDict(ddict), 0);
        assert_eq!(ZSTD_BLOCKHEADERSIZE, 3);

        let frame = include_bytes!("../../tests/fixtures/empty_l1.zst");
        assert_eq!(ZSTD_isFrame(frame), 1);
        assert_eq!(ZSTD_getFrameContentSize(frame), 0);
        assert_eq!(ZSTD_decompress(&mut [], frame), 0);
    }
}
