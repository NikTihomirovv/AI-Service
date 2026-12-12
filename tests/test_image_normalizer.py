import io

import pytest
from PIL import Image, ImageDraw

from service.image_normalizer import ImageNormalizer
from service.image_optimizer import ImageOptimizer
from service.temporary_images import InvalidImage


def encode(image, fmt="PNG", **kwargs):
    stream = io.BytesIO()
    image.save(stream, fmt, **kwargs)
    return stream.getvalue()


@pytest.mark.parametrize("source,target", [
    ((1024, 1536), (480, 854)),
    ((1024, 1536), (720, 1280)),
    ((1024, 1536), (1080, 1920)),
    ((1536, 1024), (854, 480)),
    ((1920, 1080), (1080, 1920)),
    ((1080, 1920), (1080, 1080)),
    ((480, 854), (480, 854)),
])
def test_center_fill(source, target):
    im = Image.new("RGB", source, "green")
    x, y = source[0] // 2, source[1] // 2
    ImageDraw.Draw(im).ellipse((x-100, y-100, x+100, y+100), fill="red")
    data = encode(im)
    normalized = ImageNormalizer().normalize(data, *target)
    if source == target:
        assert normalized is data
    with Image.open(io.BytesIO(normalized)) as out:
        assert out.size == target
        w, h = target
        for point in [(0, 0), (0, h-1), (w-1, 0), (w-1, h-1)]:
            assert out.getpixel(point) == (0, 128, 0)
        left, top, right, bottom = out.getchannel("R").point(lambda p: 255 if p > 128 else 0).getbbox()
        assert abs(right - left - (bottom - top)) <= 2
        assert abs(left + right - w) <= 3 and abs(top + bottom - h) <= 3
        assert abs(right - left - 201 * max(w / source[0], h / source[1])) <= 2
    result = ImageOptimizer().optimize(normalized)
    assert Image.open(io.BytesIO(result.data)).size == target


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_formats_no_reencode(fmt):
    data = encode(Image.new("RGB", (480, 854), "gold"), fmt)
    assert ImageNormalizer().normalize(data, 480, 854) is data
    resized = ImageNormalizer().normalize(data, 720, 1280)
    with Image.open(io.BytesIO(resized)) as image:
        assert image.size == (720, 1280) and image.format == "PNG"


@pytest.mark.parametrize("fmt", ["PNG", "WEBP"])
def test_alpha(fmt):
    src = Image.new("RGBA", (800, 600), (0, 0, 255, 0))
    src.paste((0, 0, 255, 127), (300, 200, 500, 400))
    data = ImageNormalizer().normalize(encode(src, fmt), 400, 400)
    with Image.open(io.BytesIO(data)) as out:
        assert out.getpixel((0, 0))[3] == 0
        assert out.getpixel((200, 200))[3] == 127


def test_exif_applied_even_at_matching_size():
    im = Image.new("RGB", (480, 854), "red")
    im.paste("blue", (0, 0, 480, 427))
    exif = Image.Exif()
    exif[274] = 3
    data = encode(im, "JPEG", exif=exif)
    with Image.open(io.BytesIO(ImageNormalizer().normalize(data, 480, 854))) as out:
        assert out.getpixel((240, 100))[0] > 240
        assert out.getpixel((240, 750))[2] > 240
        assert out.getexif().get(274, 1) == 1


@pytest.mark.parametrize("size", [(0, 854), (-1, 854), (480, 299), (5001, 5000), (480.5, 854)])
def test_bad_target(size):
    with pytest.raises(InvalidImage):
        ImageNormalizer().normalize(encode(Image.new("RGB", (320, 320))), *size)


def test_invalid_sources():
    for data in [b"invalid", encode(Image.new("L", (299, 320))), encode(Image.new("1", (5001, 5000)))]:
        with pytest.raises(InvalidImage):
            ImageNormalizer().normalize(data, 480, 854)
