"""Picture geometry and colour: frames must reach the model, and leave the encoder, as a player shows them."""

from fractions import Fraction

import numpy as np
import pytest
import torch

av = pytest.importorskip("av")

from conftest import make_clip, pattern, reference_rgb  # noqa: E402

from relayvsr_studio.engine import media  # noqa: E402

COLOUR = (192, 32, 64)


def close(a, b, tolerance):
    return max(abs(int(x) - int(y)) for x, y in zip(a, b)) <= tolerance


# ------------------------------------------------------------------ rotation / aspect


@pytest.mark.parametrize("rotation", [0, 90, 180, 270, -90])
def test_display_rotation_is_applied(tmp_path, rotation):
    """A phone clip shot upright is stored sideways plus a rotation flag; the model must see it upright."""
    plain = make_clip(tmp_path / "plain.mp4", frames=3)
    turned = make_clip(tmp_path / "turned.mp4", frames=3, rotation=rotation)
    stored = next(media.iter_frames(plain)).permute(1, 2, 0).numpy()
    shown = next(media.iter_frames(turned)).permute(1, 2, 0).numpy()
    turns = (rotation // 90) % 4
    assert shown.shape == np.rot90(stored, turns).shape
    assert np.abs(shown.astype(int) - np.rot90(stored, turns).astype(int)).max() <= 2  # rotation is counter-clockwise
    info = media.probe(turned)
    assert (info.width, info.height) == (shown.shape[1], shown.shape[0])  # the size the pipeline plans with
    assert info.rotation == turns * 90


def test_quarter_turns_ignores_odd_angles():
    assert [media.quarter_turns(a) for a in (0, 90, -90, 180, -180, 270, 89.99, None, "x")] == [0, 1, 3, 2, 2, 3, 1, 0, 0]
    assert media.quarter_turns(45) == 0  # not on the 90 degree grid: leave the picture alone


def test_sample_aspect_ratio_is_probed_written_and_survives_the_remux(tmp_path):
    """Anamorphic video (DVD: 720x480 shown as 16:9) must not come out squeezed."""
    source = make_clip(tmp_path / "dvd.mp4", size=(72, 48), sample_aspect=Fraction(32, 27), acodec="aac")
    info = media.probe(source)
    assert info.sample_aspect == Fraction(32, 27)
    assert info.to_dict()["sample_aspect"] == [32, 27]
    assert media.probe(make_clip(tmp_path / "square.mp4", frames=2)).sample_aspect == 1

    for suffix in (".mp4", ".mkv"):
        encoded = tmp_path / f"encoded{suffix}"
        writer = media.PyAVVideoWriter(encoded, info.fps, media.EncodeSettings(preset="ultrafast"), sample_aspect=info.sample_aspect)
        for index in range(6):
            writer.submit(torch.from_numpy(pattern(index, 96, 144)))
        writer.close()
        assert media.probe(encoded).sample_aspect == Fraction(32, 27)
        final = tmp_path / f"final{suffix}"
        assert media.mux_audio(source, encoded, final)
        assert media.probe(final).sample_aspect == Fraction(32, 27)


def test_rotated_anamorphic_clip_swaps_the_aspect(tmp_path):
    clip = make_clip(tmp_path / "clip.mp4", frames=2, rotation=90, sample_aspect=Fraction(4, 3))
    info = media.probe(clip)
    assert (info.width, info.height) == (48, 64) and info.sample_aspect == Fraction(3, 4)


def test_image_orientation_and_natural_order(tmp_path):
    from PIL import Image

    folder = tmp_path / "sequence"
    folder.mkdir()
    for number in (1, 2, 10):  # frame10 must come after frame2
        Image.fromarray(np.full((48, 64, 3), number * 20, np.uint8)).save(folder / f"frame{number}.png")
    assert [p.name for p in media.image_files(folder)] == ["frame1.png", "frame2.png", "frame10.png"]
    values = [int(frame[0, 0, 0]) for frame in media.iter_frames(folder)]
    assert values == [20, 40, 200]
    assert [int(frame[0, 0, 0]) for frame in media.iter_frames(folder, start_frame=1, max_frames=1)] == [40]

    photo = tmp_path / "portrait.jpg"
    image = Image.fromarray(pattern(0))
    exif = image.getexif()
    exif[0x0112] = 6  # stored landscape, to be shown turned 90 degrees clockwise
    image.save(photo, exif=exif, quality=95)
    info = media.probe(photo)
    assert (info.width, info.height) == (48, 64)
    assert tuple(next(media.iter_frames(photo)).shape) == (3, 64, 48)


# ------------------------------------------------------------------ colour


@pytest.mark.parametrize(
    ("size", "matrix", "tag"),
    [((1280, 720), "ITU709", True), ((1280, 720), "ITU709", False), ((720, 480), "ITU601", True), ((720, 480), "ITU601", False)],
)
def test_reader_uses_the_matrix_a_player_would(tmp_path, size, matrix, tag):
    """Untagged HD is BT.709 in practice; decoding it as BT.601 (the swscale default) shifts every colour."""
    clip = make_clip(tmp_path / "clip.mp4", frames=2, size=size, solid=COLOUR, colorspace=matrix, tag=tag, crf="0")
    pixel = next(media.iter_frames(clip))[:, 20, 20].tolist()
    assert close(pixel, COLOUR, 3), pixel
    assert close(pixel, reference_rgb(clip, 20, 20), 2)


@pytest.mark.parametrize("suffix", [".mp4", ".mkv"])
@pytest.mark.parametrize(("size", "space"), [((1280, 720), 1), ((720, 480), 6)])
def test_writer_converts_and_tags_for_the_output_size(tmp_path, suffix, size, space):
    """HD output is BT.709, SD output BT.601, and the file says so: every player then shows the source colours."""
    width, height = size
    target = tmp_path / f"out{suffix}"
    writer = media.PyAVVideoWriter(target, Fraction(24), media.EncodeSettings(crf=0, preset="ultrafast"))
    frame = torch.tensor(COLOUR, dtype=torch.uint8).expand(height, width, 3).contiguous()
    for _ in range(3):
        writer.submit(frame)
    writer.close()
    with av.open(str(target)) as container:
        decoded = next(container.decode(video=0))
        assert decoded.colorspace == space and decoded.color_range == 1
        context = container.streams.video[0].codec_context
        assert (context.color_primaries, context.color_trc) == (space, space)
    assert close(reference_rgb(target, 20, 20), COLOUR, 1), reference_rgb(target, 20, 20)
    assert close(next(media.iter_frames(target))[:, 20, 20].tolist(), COLOUR, 3)  # and our own reader agrees


def test_colour_tags_survive_the_audio_remux(tmp_path):
    source = make_clip(tmp_path / "source.mp4", acodec="aac")
    encoded = tmp_path / "encoded.mp4"
    writer = media.PyAVVideoWriter(encoded, Fraction(12), media.EncodeSettings(crf=0, preset="ultrafast"))
    frame = torch.tensor(COLOUR, dtype=torch.uint8).expand(720, 1280, 3).contiguous()
    for _ in range(3):
        writer.submit(frame)
    writer.close()
    final = tmp_path / "final.mp4"
    assert media.mux_audio(source, encoded, final)
    assert close(reference_rgb(final, 20, 20), COLOUR, 1)
    with av.open(str(final)) as container:
        assert next(container.decode(video=0)).colorspace == 1


def test_constants_match_libav():
    from av.video.reformatter import ColorPrimaries, ColorRange, ColorTrc

    assert media._RANGE_LIMITED == ColorRange.MPEG.value
    assert (media._TRC_BT709, media._TRC_SMPTE170M, media._TRC_PQ, media._TRC_HLG) == (
        ColorTrc.BT709.value, ColorTrc.SMPTE170M.value, ColorTrc.SMPTE2084.value, ColorTrc.ARIB_STD_B67.value,
    )
    assert (media._PRI_BT709, media._PRI_SMPTE170M) == (ColorPrimaries.BT709.value, ColorPrimaries.SMPTE170M.value)
    assert media.is_hd(1280, 720) and media.is_hd(1024, 720) and not media.is_hd(720, 576) and not media.is_hd(854, 480)
