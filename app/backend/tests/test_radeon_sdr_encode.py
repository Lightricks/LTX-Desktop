import av
import numpy as np
import pytest
import torch
from ltx_pipelines.utils.media_io import encode_video
from ltx_pipelines.utils.media_io.video_processor import SdrChunkProcessor

from inference.patches import radeon_sdr_encode


@pytest.fixture
def radeon_writer():
    # Exercise the real processor and software codec with CPU tensors on CI.
    original = SdrChunkProcessor.process
    radeon_sdr_encode.install()
    try:
        yield
    finally:
        SdrChunkProcessor.process = original


def test_color_bars_and_uniform_frames_survive_native_h264_round_trip(tmp_path, radeon_writer):
    colors = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=torch.bfloat16)
    bars = colors.repeat_interleave(32, dim=0).expand(48, -1, -1)
    green = colors[1].expand_as(bars)
    frames = torch.stack((bars, bars.flip(1), green, torch.zeros_like(green)))
    path = tmp_path / "keyframes.mp4"
    encode_video(frames, 24, None, path, video_chunks_number=1)

    with av.open(path) as container:
        stream = container.streams.video[0]
        assert stream.codec_context.colorspace == 1   # BT.709
        assert stream.codec_context.color_range == 1  # limited
        # Read the encoded planes directly. A swscale RGB conversion can default
        # to the SD matrix on a frame this small even when the stream tags BT.709.
        decoded = []
        for frame in container.decode(stream):
            yuv = frame.to_ndarray(format="yuv420p")
            y = yuv[:48]
            u, v = yuv[48:].reshape(2, 24, 64)
            centers = np.array([16, 48, 80, 112])
            decoded.append(np.stack([y[24, centers], u[12, centers // 2], v[12, centers // 2]], axis=-1))
    assert len(decoded) == len(frames)
    bars_yuv = np.array([[63, 102, 240], [173, 42, 26], [32, 240, 118], [235, 128, 128]])
    black_yuv = np.tile([16, 128, 128], (4, 1))
    expected = np.stack([bars_yuv, bars_yuv[::-1], np.tile(bars_yuv[1], (4, 1)), black_yuv])
    np.testing.assert_allclose(decoded, expected, atol=3)


@pytest.mark.parametrize("bad_pixel", [float("nan"), float("inf"), -float("inf")])
def test_bad_decoder_sample_aborts_and_removes_partial_mp4(tmp_path, radeon_writer, bad_pixel):
    frames = torch.zeros(10, 32, 32, 3)
    frames[-1, -1, -1, 2] = bad_pixel
    path = tmp_path / "bad.mp4"
    with pytest.raises(ValueError, match="before H.264 encoding"):
        encode_video(frames, 24, None, path, video_chunks_number=1)
    assert not path.exists()
