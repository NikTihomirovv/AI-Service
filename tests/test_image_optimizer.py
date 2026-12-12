import io
import os

import pytest
from PIL import Image

from config.dataclasses import ImageOptimizerConfig
from config.loader import load_video_config
from service.image_optimizer import ImageOptimizer
from service.temporary_images import InvalidImage, TemporaryImageStore


def encode(image, fmt="PNG", **kwargs):
    stream = io.BytesIO()
    image.save(stream, fmt, **kwargs)
    return stream.getvalue()


@pytest.mark.parametrize("fmt,ext", [("JPEG", ".jpg"), ("PNG", ".png"), ("WEBP", ".webp")])
def test_compact_image_unchanged(fmt, ext):
    data = encode(Image.new("RGB", (300, 400)), fmt)
    result = ImageOptimizer().optimize(data)
    assert result.data is data and result.quality is None
    assert result.mime_type == "image/" + fmt.lower()
    assert result.extension == ext


def test_alpha_and_resolution(tmp_path):
    image = Image.new("RGBA", (1080, 1920), "blue")
    image.putalpha(Image.linear_gradient("L").resize(image.size))
    result = ImageOptimizer().optimize(encode(image, compress_level=0))
    assert result.quality == 90
    with Image.open(io.BytesIO(result.data)) as out:
        assert out.size == image.size
        assert out.getchannel("A").tobytes() == image.getchannel("A").tobytes()
    store = TemporaryImageStore(str(tmp_path), 30, 10485760)
    token = store.save_bytes(result.data, result.extension)
    assert store.read(token) == (result.data, result.mime_type)
    os.utime(tmp_path / token, (1, 1))
    store.cleanup()
    assert not list(tmp_path.iterdir())


def test_exif_rotation():
    exif = Image.Exif()
    exif[274] = 6
    frame = Image.new("RGB", (640, 320), "red")
    frame.paste("blue", (0, 0, 320, 320))
    data = encode(frame, "JPEG", exif=exif)
    result = ImageOptimizer(ImageOptimizerConfig(target_size_kb=1)).optimize(data)
    with Image.open(io.BytesIO(result.data)) as out:
        assert out.size == (320, 640)
        assert out.getpixel((100, 100))[2] > 200
        assert out.getexif().get(274, 1) == 1


def test_config_and_disabled(monkeypatch):
    monkeypatch.setenv("VIDEO_IMAGE_OPTIMIZER_ENABLED", "false")
    cfg = load_video_config({"image_optimizer": {"target_size_kb": 1, "max_size_kb": 2}})
    data = encode(Image.new("RGB", (320, 320)), compress_level=0)
    assert ImageOptimizer(cfg.image_optimizer).optimize(data).data is data
    with pytest.raises(ValueError):
        ImageOptimizerConfig(quality_step=0)
    with pytest.raises(ValueError):
        ImageOptimizerConfig(max_size_kb=100)


def test_min_quality_inclusive_and_soft_target():
    data = encode(Image.effect_noise((400, 400), 40), compress_level=0)
    result = ImageOptimizer(ImageOptimizerConfig(target_size_kb=1, quality_step=12)).optimize(data)
    assert result.quality == 65
    assert 1024 < len(result.data) <= 300 * 1024


def test_reject_animation():
    image = Image.new("RGB", (320, 320))
    data = encode(image, save_all=True, append_images=[Image.new("RGB", image.size, "blue")])
    with pytest.raises(InvalidImage):
        ImageOptimizer().optimize(data)
