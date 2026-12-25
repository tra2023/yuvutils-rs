use yuv::{
    rgba_to_bgra, rgba_to_yuv420, rgba_to_yuv_nv12, yuv400_to_rgba, yuv420_to_rgb,
    yuv420_to_yuyv422, yuv420_to_yuyv422_p16, yuv_nv12_to_rgba, yuyv422_to_rgb, yuyv422_to_yuv422,
    yuyv422_to_yuv422_p16, BufferStoreMut, YuvBiPlanarImage, YuvBiPlanarImageMut,
    YuvConversionMode, YuvGrayImage, YuvPackedImage, YuvPackedImageMut, YuvPlanarImage,
    YuvPlanarImageMut, YuvRange, YuvStandardMatrix,
};

fn sample8(i: usize) -> u8 {
    ((i.wrapping_mul(37) + 11) % 251) as u8
}

fn sample16(i: usize) -> u16 {
    ((i.wrapping_mul(977) + 123) % 65521) as u16
}

#[test]
fn yuv420_to_yuyv422_minimal_padded_plane() {
    let (width, height) = (33u32, 4u32);
    let y_stride = 64usize;
    let u_stride = 32usize;
    let v_stride = 36usize;
    let chroma_width = width.div_ceil(2) as usize;
    let chroma_height = height.div_ceil(2) as usize;
    let y_min = y_stride * (height as usize - 1) + width as usize;
    let u_min = u_stride * (chroma_height - 1) + chroma_width;
    let v_min = v_stride * (chroma_height - 1) + chroma_width;
    let y_full: Vec<u8> = (0..y_stride * height as usize).map(sample8).collect();
    let u_full: Vec<u8> = (0..u_stride * chroma_height).map(sample8).collect();
    let v_full: Vec<u8> = (0..v_stride * chroma_height).map(sample8).collect();
    let packed_stride = 2 * (width as usize + 1);
    let packed_len = packed_stride * height as usize;

    let mut reference = vec![0xCCu8; packed_len];
    let src = YuvPlanarImage {
        y_plane: &y_full,
        y_stride: y_stride as u32,
        u_plane: &u_full,
        u_stride: u_stride as u32,
        v_plane: &v_full,
        v_stride: v_stride as u32,
        width,
        height,
    };
    let mut dst = YuvPackedImageMut {
        yuy: BufferStoreMut::Borrowed(&mut reference),
        yuy_stride: packed_stride as u32,
        width,
        height,
    };
    yuv420_to_yuyv422(&mut dst, &src).unwrap();

    let mut actual = vec![0xCCu8; packed_len];
    let src = YuvPlanarImage {
        y_plane: &y_full[..y_min],
        y_stride: y_stride as u32,
        u_plane: &u_full[..u_min],
        u_stride: u_stride as u32,
        v_plane: &v_full[..v_min],
        v_stride: v_stride as u32,
        width,
        height,
    };
    let mut dst = YuvPackedImageMut {
        yuy: BufferStoreMut::Borrowed(&mut actual),
        yuy_stride: packed_stride as u32,
        width,
        height,
    };
    yuv420_to_yuyv422(&mut dst, &src).unwrap();
    assert_eq!(actual, reference);

    // Every luma sample, including the last rows, must come from the source plane.
    for y in 0..height as usize {
        for x in 0..width as usize {
            let packed_y = y * packed_stride + (x / 2) * 4 + (x % 2) * 2;
            assert_eq!(
                actual[packed_y],
                y_full[y * y_stride + x],
                "luma at ({x}, {y})"
            );
        }
    }
}

#[test]
fn yuv420_to_yuyv422_p16_minimal_padded_plane() {
    let (width, height) = (33u32, 4u32);
    let y_stride = 48usize;
    let u_stride = 24usize;
    let v_stride = 28usize;
    let chroma_width = width.div_ceil(2) as usize;
    let chroma_height = height.div_ceil(2) as usize;
    let y_min = y_stride * (height as usize - 1) + width as usize;
    let u_min = u_stride * (chroma_height - 1) + chroma_width;
    let v_min = v_stride * (chroma_height - 1) + chroma_width;
    let y_full: Vec<u16> = (0..y_stride * height as usize).map(sample16).collect();
    let u_full: Vec<u16> = (0..u_stride * chroma_height).map(sample16).collect();
    let v_full: Vec<u16> = (0..v_stride * chroma_height).map(sample16).collect();
    let packed_stride = 2 * (width as usize + 1);
    let packed_len = packed_stride * height as usize;

    let mut reference = vec![0xCCCCu16; packed_len];
    let src = YuvPlanarImage {
        y_plane: &y_full,
        y_stride: y_stride as u32,
        u_plane: &u_full,
        u_stride: u_stride as u32,
        v_plane: &v_full,
        v_stride: v_stride as u32,
        width,
        height,
    };
    let mut dst = YuvPackedImageMut {
        yuy: BufferStoreMut::Borrowed(&mut reference),
        yuy_stride: packed_stride as u32,
        width,
        height,
    };
    yuv420_to_yuyv422_p16(&mut dst, &src).unwrap();

    let mut actual = vec![0xCCCCu16; packed_len];
    let src = YuvPlanarImage {
        y_plane: &y_full[..y_min],
        y_stride: y_stride as u32,
        u_plane: &u_full[..u_min],
        u_stride: u_stride as u32,
        v_plane: &v_full[..v_min],
        v_stride: v_stride as u32,
        width,
        height,
    };
    let mut dst = YuvPackedImageMut {
        yuy: BufferStoreMut::Borrowed(&mut actual),
        yuy_stride: packed_stride as u32,
        width,
        height,
    };
    yuv420_to_yuyv422_p16(&mut dst, &src).unwrap();
    assert_eq!(actual, reference);

    for y in 0..height as usize {
        for x in 0..width as usize {
            let packed_y = y * packed_stride + (x / 2) * 4 + (x % 2) * 2;
            assert_eq!(
                actual[packed_y],
                y_full[y * y_stride + x],
                "luma at ({x}, {y})"
            );
        }
    }
}

#[test]
fn yuyv422_to_yuv422_minimal_padded_destination() {
    let (width, height) = (96u32, 4u32);
    let y_stride = 112usize;
    let u_stride = 64usize;
    let v_stride = 72usize;
    let chroma_width = width.div_ceil(2) as usize;
    let packed_stride = 2 * width as usize;
    let packed: Vec<u8> = (0..packed_stride * height as usize).map(sample8).collect();
    let src = YuvPackedImage {
        yuy: &packed,
        yuy_stride: packed_stride as u32,
        width,
        height,
    };

    let y_min = y_stride * (height as usize - 1) + width as usize;
    let u_min = u_stride * (height as usize - 1) + chroma_width;
    let v_min = v_stride * (height as usize - 1) + chroma_width;

    let mut reference_y = vec![0u8; y_stride * height as usize];
    let mut reference_u = vec![0u8; u_stride * height as usize];
    let mut reference_v = vec![0u8; v_stride * height as usize];
    let mut dst = YuvPlanarImageMut {
        y_plane: BufferStoreMut::Borrowed(&mut reference_y),
        y_stride: y_stride as u32,
        u_plane: BufferStoreMut::Borrowed(&mut reference_u),
        u_stride: u_stride as u32,
        v_plane: BufferStoreMut::Borrowed(&mut reference_v),
        v_stride: v_stride as u32,
        width,
        height,
    };
    yuyv422_to_yuv422(&mut dst, &src).unwrap();

    let mut actual_y = vec![0xAAu8; y_min];
    let mut actual_u = vec![0xAAu8; u_min];
    let mut actual_v = vec![0xAAu8; v_min];
    let mut dst = YuvPlanarImageMut {
        y_plane: BufferStoreMut::Borrowed(&mut actual_y),
        y_stride: y_stride as u32,
        u_plane: BufferStoreMut::Borrowed(&mut actual_u),
        u_stride: u_stride as u32,
        v_plane: BufferStoreMut::Borrowed(&mut actual_v),
        v_stride: v_stride as u32,
        width,
        height,
    };
    yuyv422_to_yuv422(&mut dst, &src).unwrap();

    for y in 0..height as usize {
        for x in 0..width as usize {
            let packed_x = (x / 2) * 4 + (x % 2) * 2;
            assert_eq!(
                actual_y[y * y_stride + x],
                packed[y * packed_stride + packed_x],
                "luma at ({x}, {y})"
            );
            assert_eq!(actual_y[y * y_stride + x], reference_y[y * y_stride + x]);
        }
        for x in 0..chroma_width {
            assert_eq!(
                actual_u[y * u_stride + x],
                packed[y * packed_stride + x * 4 + 1]
            );
            assert_eq!(
                actual_v[y * v_stride + x],
                packed[y * packed_stride + x * 4 + 3]
            );
        }
    }
}

#[test]
fn yuyv422_to_yuv422_p16_minimal_padded_destination() {
    let (width, height) = (97u32, 4u32);
    let y_stride = 112usize;
    let u_stride = 64usize;
    let v_stride = 72usize;
    let chroma_width = width.div_ceil(2) as usize;
    let packed_stride = 2 * (width as usize + 1);
    let packed: Vec<u16> = (0..packed_stride * height as usize).map(sample16).collect();
    let src = YuvPackedImage {
        yuy: &packed,
        yuy_stride: packed_stride as u32,
        width,
        height,
    };

    let y_min = y_stride * (height as usize - 1) + width as usize;
    let u_min = u_stride * (height as usize - 1) + chroma_width;
    let v_min = v_stride * (height as usize - 1) + chroma_width;
    let mut actual_y = vec![0xAAAAu16; y_min];
    let mut actual_u = vec![0xAAAAu16; u_min];
    let mut actual_v = vec![0xAAAAu16; v_min];
    let mut dst = YuvPlanarImageMut {
        y_plane: BufferStoreMut::Borrowed(&mut actual_y),
        y_stride: y_stride as u32,
        u_plane: BufferStoreMut::Borrowed(&mut actual_u),
        u_stride: u_stride as u32,
        v_plane: BufferStoreMut::Borrowed(&mut actual_v),
        v_stride: v_stride as u32,
        width,
        height,
    };
    yuyv422_to_yuv422_p16(&mut dst, &src).unwrap();

    for y in 0..height as usize {
        for x in 0..width as usize {
            let packed_x = (x / 2) * 4 + (x % 2) * 2;
            assert_eq!(
                actual_y[y * y_stride + x],
                packed[y * packed_stride + packed_x],
                "luma at ({x}, {y})"
            );
        }
        for x in 0..chroma_width {
            assert_eq!(
                actual_u[y * u_stride + x],
                packed[y * packed_stride + x * 4 + 1]
            );
            assert_eq!(
                actual_v[y * v_stride + x],
                packed[y * packed_stride + x * 4 + 3]
            );
        }
    }
}

#[test]
fn rgba_to_bgra_minimal_padded_buffer() {
    let (width, height) = (5u32, 3u32);
    let stride = 28usize;
    let channels = 4usize;
    let min_len = stride * (height as usize - 1) + width as usize * channels;
    let full_len = stride * height as usize;
    let full_src: Vec<u8> = (0..full_len).map(sample8).collect();
    let mut reference = vec![0u8; full_len];
    rgba_to_bgra(
        &full_src,
        stride as u32,
        &mut reference,
        stride as u32,
        width,
        height,
    )
    .unwrap();

    let mut actual = vec![0x55u8; min_len];
    rgba_to_bgra(
        &full_src[..min_len],
        stride as u32,
        &mut actual,
        stride as u32,
        width,
        height,
    )
    .unwrap();

    for y in 0..height as usize {
        for x in 0..width as usize * channels {
            assert_eq!(
                actual[y * stride + x],
                reference[y * stride + x],
                "pixel byte at ({x}, {y})"
            );
        }
    }
}

#[test]
fn yuyv422_to_rgb_minimal_padded_destination() {
    let (width, height) = (97u32, 3u32);
    let channels = 4usize;
    let packed_stride = 2 * (width as usize + 1);
    let packed: Vec<u8> = (0..packed_stride * height as usize).map(sample8).collect();
    let src = YuvPackedImage {
        yuy: &packed,
        yuy_stride: packed_stride as u32,
        width,
        height,
    };
    let dst_stride = 416usize;
    let min_len = dst_stride * (height as usize - 1) + width as usize * channels;
    let full_len = dst_stride * height as usize;
    let mut reference = vec![0u8; full_len];
    yuv::yuyv422_to_bgra(
        &src,
        &mut reference,
        dst_stride as u32,
        YuvRange::Limited,
        YuvStandardMatrix::Bt601,
    )
    .unwrap();

    let mut actual = vec![0x5Au8; min_len];
    yuv::yuyv422_to_bgra(
        &src,
        &mut actual,
        dst_stride as u32,
        YuvRange::Limited,
        YuvStandardMatrix::Bt601,
    )
    .unwrap();

    for y in 0..height as usize {
        assert_eq!(
            &actual[y * dst_stride..y * dst_stride + width as usize * channels],
            &reference[y * dst_stride..y * dst_stride + width as usize * channels]
        );
    }
}

#[test]
fn yuv_nv12_to_rgba_minimal_padded_buffers() {
    let (width, height) = (33u32, 5u32);
    let y_stride = 64usize;
    let uv_stride = 48usize;
    let chroma_width = width.div_ceil(2) as usize * 2;
    let chroma_height = height.div_ceil(2) as usize;
    let y_min = y_stride * (height as usize - 1) + width as usize;
    let uv_min = uv_stride * (chroma_height - 1) + chroma_width;
    let y_full: Vec<u8> = (0..y_stride * height as usize).map(sample8).collect();
    let uv_full: Vec<u8> = (0..uv_stride * chroma_height).map(sample8).collect();
    let rgba_stride = 160usize;
    let channels = 4usize;
    let rgba_min = rgba_stride * (height as usize - 1) + width as usize * channels;
    let rgba_full_len = rgba_stride * height as usize;

    let mut reference = vec![0u8; rgba_full_len];
    let src = YuvBiPlanarImage {
        y_plane: &y_full,
        y_stride: y_stride as u32,
        uv_plane: &uv_full,
        uv_stride: uv_stride as u32,
        width,
        height,
    };
    yuv_nv12_to_rgba(
        &src,
        &mut reference,
        rgba_stride as u32,
        YuvRange::Limited,
        YuvStandardMatrix::Bt601,
        YuvConversionMode::Balanced,
    )
    .unwrap();

    let mut actual = vec![0x5Au8; rgba_min];
    let src = YuvBiPlanarImage {
        y_plane: &y_full[..y_min],
        y_stride: y_stride as u32,
        uv_plane: &uv_full[..uv_min],
        uv_stride: uv_stride as u32,
        width,
        height,
    };
    yuv_nv12_to_rgba(
        &src,
        &mut actual,
        rgba_stride as u32,
        YuvRange::Limited,
        YuvStandardMatrix::Bt601,
        YuvConversionMode::Balanced,
    )
    .unwrap();

    for y in 0..height as usize {
        assert_eq!(
            &actual[y * rgba_stride..y * rgba_stride + width as usize * channels],
            &reference[y * rgba_stride..y * rgba_stride + width as usize * channels],
            "row {y}"
        );
    }
}

#[test]
fn rgba_to_yuv_nv12_minimal_padded_buffers() {
    let (width, height) = (33u32, 5u32);
    let rgba_stride = 160usize;
    let channels = 4usize;
    let rgba_min = rgba_stride * (height as usize - 1) + width as usize * channels;
    let rgba_full: Vec<u8> = (0..rgba_stride * height as usize).map(sample8).collect();
    let y_stride = 64usize;
    let uv_stride = 48usize;
    let chroma_width = width.div_ceil(2) as usize * 2;
    let chroma_height = height.div_ceil(2) as usize;
    let y_min = y_stride * (height as usize - 1) + width as usize;
    let uv_min = uv_stride * (chroma_height - 1) + chroma_width;

    let mut reference_y = vec![0u8; y_stride * height as usize];
    let mut reference_uv = vec![0u8; uv_stride * chroma_height];
    let mut dst = YuvBiPlanarImageMut {
        y_plane: BufferStoreMut::Borrowed(&mut reference_y),
        y_stride: y_stride as u32,
        uv_plane: BufferStoreMut::Borrowed(&mut reference_uv),
        uv_stride: uv_stride as u32,
        width,
        height,
    };
    rgba_to_yuv_nv12(
        &mut dst,
        &rgba_full,
        rgba_stride as u32,
        YuvRange::Limited,
        YuvStandardMatrix::Bt601,
        YuvConversionMode::Balanced,
    )
    .unwrap();

    let mut actual_y = vec![0x5Au8; y_min];
    let mut actual_uv = vec![0x5Au8; uv_min];
    let mut dst = YuvBiPlanarImageMut {
        y_plane: BufferStoreMut::Borrowed(&mut actual_y),
        y_stride: y_stride as u32,
        uv_plane: BufferStoreMut::Borrowed(&mut actual_uv),
        uv_stride: uv_stride as u32,
        width,
        height,
    };
    rgba_to_yuv_nv12(
        &mut dst,
        &rgba_full[..rgba_min],
        rgba_stride as u32,
        YuvRange::Limited,
        YuvStandardMatrix::Bt601,
        YuvConversionMode::Balanced,
    )
    .unwrap();

    for y in 0..height as usize {
        assert_eq!(
            &actual_y[y * y_stride..y * y_stride + width as usize],
            &reference_y[y * y_stride..y * y_stride + width as usize],
            "luma row {y}"
        );
    }
    for y in 0..chroma_height {
        assert_eq!(
            &actual_uv[y * uv_stride..y * uv_stride + chroma_width],
            &reference_uv[y * uv_stride..y * uv_stride + chroma_width],
            "chroma row {y}"
        );
    }
}

#[test]
fn rgba_to_yuv420_minimal_padded_buffers() {
    let (width, height) = (33u32, 5u32);
    let rgba_stride = 160usize;
    let channels = 4usize;
    let rgba_min = rgba_stride * (height as usize - 1) + width as usize * channels;
    let rgba_full: Vec<u8> = (0..rgba_stride * height as usize).map(sample8).collect();
    let y_stride = 64usize;
    let u_stride = 24usize;
    let v_stride = 28usize;
    let chroma_width = width.div_ceil(2) as usize;
    let chroma_height = height.div_ceil(2) as usize;
    let y_min = y_stride * (height as usize - 1) + width as usize;
    let u_min = u_stride * (chroma_height - 1) + chroma_width;
    let v_min = v_stride * (chroma_height - 1) + chroma_width;

    let mut reference_y = vec![0u8; y_stride * height as usize];
    let mut reference_u = vec![0u8; u_stride * chroma_height];
    let mut reference_v = vec![0u8; v_stride * chroma_height];
    let mut dst = YuvPlanarImageMut {
        y_plane: BufferStoreMut::Borrowed(&mut reference_y),
        y_stride: y_stride as u32,
        u_plane: BufferStoreMut::Borrowed(&mut reference_u),
        u_stride: u_stride as u32,
        v_plane: BufferStoreMut::Borrowed(&mut reference_v),
        v_stride: v_stride as u32,
        width,
        height,
    };
    rgba_to_yuv420(
        &mut dst,
        &rgba_full,
        rgba_stride as u32,
        YuvRange::Limited,
        YuvStandardMatrix::Bt601,
        YuvConversionMode::Balanced,
    )
    .unwrap();

    let mut actual_y = vec![0x5Au8; y_min];
    let mut actual_u = vec![0x5Au8; u_min];
    let mut actual_v = vec![0x5Au8; v_min];
    let mut dst = YuvPlanarImageMut {
        y_plane: BufferStoreMut::Borrowed(&mut actual_y),
        y_stride: y_stride as u32,
        u_plane: BufferStoreMut::Borrowed(&mut actual_u),
        u_stride: u_stride as u32,
        v_plane: BufferStoreMut::Borrowed(&mut actual_v),
        v_stride: v_stride as u32,
        width,
        height,
    };
    rgba_to_yuv420(
        &mut dst,
        &rgba_full[..rgba_min],
        rgba_stride as u32,
        YuvRange::Limited,
        YuvStandardMatrix::Bt601,
        YuvConversionMode::Balanced,
    )
    .unwrap();

    for y in 0..height as usize {
        assert_eq!(
            &actual_y[y * y_stride..y * y_stride + width as usize],
            &reference_y[y * y_stride..y * y_stride + width as usize],
            "luma row {y}"
        );
    }
    for y in 0..chroma_height {
        assert_eq!(
            &actual_u[y * u_stride..y * u_stride + chroma_width],
            &reference_u[y * u_stride..y * u_stride + chroma_width],
            "u row {y}"
        );
        assert_eq!(
            &actual_v[y * v_stride..y * v_stride + chroma_width],
            &reference_v[y * v_stride..y * v_stride + chroma_width],
            "v row {y}"
        );
    }
}

#[test]
fn yuv400_to_rgba_minimal_padded_buffers() {
    let (width, height) = (33u32, 5u32);
    let y_stride = 64usize;
    let y_min = y_stride * (height as usize - 1) + width as usize;
    let y_full: Vec<u8> = (0..y_stride * height as usize).map(sample8).collect();
    let rgba_stride = 160usize;
    let channels = 4usize;
    let rgba_min = rgba_stride * (height as usize - 1) + width as usize * channels;
    let rgba_full_len = rgba_stride * height as usize;

    let mut reference = vec![0u8; rgba_full_len];
    let src = YuvGrayImage {
        y_plane: &y_full,
        y_stride: y_stride as u32,
        width,
        height,
    };
    yuv400_to_rgba(
        &src,
        &mut reference,
        rgba_stride as u32,
        YuvRange::Limited,
        YuvStandardMatrix::Bt601,
    )
    .unwrap();

    let mut actual = vec![0x5Au8; rgba_min];
    let src = YuvGrayImage {
        y_plane: &y_full[..y_min],
        y_stride: y_stride as u32,
        width,
        height,
    };
    yuv400_to_rgba(
        &src,
        &mut actual,
        rgba_stride as u32,
        YuvRange::Limited,
        YuvStandardMatrix::Bt601,
    )
    .unwrap();

    for y in 0..height as usize {
        assert_eq!(
            &actual[y * rgba_stride..y * rgba_stride + width as usize * channels],
            &reference[y * rgba_stride..y * rgba_stride + width as usize * channels],
            "row {y}"
        );
    }
}

#[test]
fn yuv420_to_rgb_minimal_padded_buffers() {
    let (width, height) = (33u32, 4u32);
    let y_stride = 64usize;
    let u_stride = 24usize;
    let v_stride = 28usize;
    let chroma_width = width.div_ceil(2) as usize;
    let chroma_height = height.div_ceil(2) as usize;
    let y_min = y_stride * (height as usize - 1) + width as usize;
    let u_min = u_stride * (chroma_height - 1) + chroma_width;
    let v_min = v_stride * (chroma_height - 1) + chroma_width;
    let y_full: Vec<u8> = (0..y_stride * height as usize).map(sample8).collect();
    let u_full: Vec<u8> = (0..u_stride * chroma_height).map(sample8).collect();
    let v_full: Vec<u8> = (0..v_stride * chroma_height).map(sample8).collect();
    let rgba_stride = 128usize;
    let channels = 3usize;
    let rgba_min = rgba_stride * (height as usize - 1) + width as usize * channels;
    let rgba_full_len = rgba_stride * height as usize;

    let mut reference = vec![0u8; rgba_full_len];
    let src = YuvPlanarImage {
        y_plane: &y_full,
        y_stride: y_stride as u32,
        u_plane: &u_full,
        u_stride: u_stride as u32,
        v_plane: &v_full,
        v_stride: v_stride as u32,
        width,
        height,
    };
    yuv420_to_rgb(
        &src,
        &mut reference,
        rgba_stride as u32,
        YuvRange::Limited,
        YuvStandardMatrix::Bt601,
    )
    .unwrap();

    let mut actual = vec![0x5Au8; rgba_min];
    let src = YuvPlanarImage {
        y_plane: &y_full[..y_min],
        y_stride: y_stride as u32,
        u_plane: &u_full[..u_min],
        u_stride: u_stride as u32,
        v_plane: &v_full[..v_min],
        v_stride: v_stride as u32,
        width,
        height,
    };
    yuv420_to_rgb(
        &src,
        &mut actual,
        rgba_stride as u32,
        YuvRange::Limited,
        YuvStandardMatrix::Bt601,
    )
    .unwrap();

    for y in 0..height as usize {
        assert_eq!(
            &actual[y * rgba_stride..y * rgba_stride + width as usize * channels],
            &reference[y * rgba_stride..y * rgba_stride + width as usize * channels],
            "row {y}"
        );
    }
}

#[test]
fn yuyv422_to_rgb_minimal_packed_source() {
    let width = 96u32;
    let height = 4u32;
    let packed_stride = 2 * width as usize;
    let packed: Vec<u8> = (0..packed_stride * height as usize).map(sample8).collect();
    let src = YuvPackedImage {
        yuy: &packed,
        yuy_stride: packed_stride as u32,
        width,
        height,
    };
    let rgb_stride = 96 * 3usize;
    let mut reference = vec![0u8; rgb_stride * height as usize];
    yuyv422_to_rgb(
        &src,
        &mut reference,
        rgb_stride as u32,
        YuvRange::Limited,
        YuvStandardMatrix::Bt601,
    )
    .unwrap();

    let mut actual = vec![0u8; rgb_stride * height as usize];
    yuyv422_to_rgb(
        &src,
        &mut actual,
        rgb_stride as u32,
        YuvRange::Limited,
        YuvStandardMatrix::Bt601,
    )
    .unwrap();
    assert_eq!(actual, reference);
}
