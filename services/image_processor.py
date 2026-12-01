from io import BytesIO
from math import isfinite
from xml.etree import ElementTree as ET

from PIL import Image, ImageFilter, ImageOps, ImageStat, ExifTags


class ImageInputError(ValueError):
    def __init__(self, code: str, status_code: int, message: str):
        super().__init__(message)
        self.code = code
        self.status_code = status_code

# 바이트 -> 텍스트
def _text(value) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    return value.strip(" \t\r\n\x00") if isinstance(value, str) else ""

class _XmpTreeBuilder(ET.TreeBuilder):
    def doctype(self, name, pubid, system):
        raise ValueError("DTD가 포함된 XMP")

# xmp 정보 추출
def _xmp_fields(uploaded: Image.Image) -> dict:
    # JPEG XMP 패킷 및 PNG의 표준 XMP 텍스트 키
    packet = uploaded.info.get("xmp") or uploaded.info.get("XML:com.adobe.xmp")
    if not packet:
        return {}
    parser = ET.XMLParser(target=_XmpTreeBuilder())
    root = ET.fromstring(packet, parser=parser)
    fields = {}
    for element in root.iter():
        for tag, value in [(element.tag, element.text), *element.attrib.items()]:
            key = tag.rsplit("}", 1)[-1]
            if key in {"Make", "Model", "DateTimeOriginal", "CreatorTool", "Software"} and _text(value):
                fields.setdefault(key, []).append(_text(value))
    return fields

# 메타데이터 추출 및 편집 기록 확인
def extract_metadata(uploaded: Image.Image) -> dict:
    has_metadata = bool(
    uploaded.info.get("exif")
    or uploaded.info.get("xmp")
    or uploaded.info.get("XML:com.adobe.xmp")
)
    
    try:
        exif = uploaded.getexif()
        make = _text(exif.get(271))
        model = _text(exif.get(272))
        software = _text(exif.get(305))
    except (ValueError, TypeError, OSError, SyntaxError):
        exif = {}
        make = model = software = ""

    try:
        detail = exif.get_ifd(ExifTags.IFD.Exif) if exif else {}
        captured = _text(detail.get(36867)) or _text(exif.get(36867))
    except (ValueError, TypeError, OSError, SyntaxError, KeyError):
        captured = ""

    try:
        xmp = _xmp_fields(uploaded)
    except (ET.ParseError, ValueError, LookupError):
        xmp = {}

    make = make or next(iter(xmp.get("Make", [])), "")
    model = model or next(iter(xmp.get("Model", [])), "")
    captured = captured or next(iter(xmp.get("DateTimeOriginal", [])), "")
    device = model if make and model.casefold().startswith(make.casefold()) else " ".join(filter(None, (make, model)))
    programs = list(filter(None, [software, *xmp.get("CreatorTool", []), *xmp.get("Software", [])]))
    editors = ("photoshop", "lightroom", "gimp", "snapseed", "affinity photo", "stable diffusion")
    editor = next((p for p in programs if any(name in p.casefold() for name in editors)), None)

    # 편집 기록 상태 결정
    has_metadata = bool(has_metadata or exif or xmp)

    if editor:
        status = "EDITED"
    elif device or captured:
        status = "NOT_EDITED"
    elif not has_metadata and not programs and not exif and not xmp:
        status = "NO_METADATA"
    else:
        status = "UNKNOWN"

    return {"device": device or None, "capturedAt": captured or None,
            "software": editor or next(iter(programs), None), "editStatus": status, "metadataStatus": "EXISTS" if has_metadata else "NONE"}

def _prepare(data: bytes, max_side: int | None, include_metadata: bool):
    if not data:
        raise ImageInputError("EMPTY_FILE", 400, "이미지가 비어 있음")
    if len(data) > 10_000_000:
        raise ImageInputError("IMAGE_SIZE_EXCEEDED", 413, "사진 용량이 10MB를 초과함")
    if max_side is not None and max_side <= 0:
        raise ValueError("이미지 크기는 1픽셀 이상이어야 함")
    if not data.startswith((b"\xff\xd8", b"\x89PNG\r\n\x1a\n")):
        raise ImageInputError("INVALID_IMAGE_EXTENSION", 415, "JPG 또는 PNG 사진만 지원함")

    try:
        with Image.open(BytesIO(data), formats=["JPEG", "PNG"]) as uploaded:
            if uploaded.width * uploaded.height > 25_000_000:
                raise ImageInputError("TOO_MANY_PIXELS", 413, "사진 크기가 너무 큼")
            
            uploaded.load()
            metadata = extract_metadata(uploaded) if include_metadata else None
            upright = ImageOps.exif_transpose(uploaded)
            if "A" in upright.getbands() or "transparency" in upright.info:
                rgba = upright.convert("RGBA")
                original = Image.new("RGB", rgba.size, "white")
                original.paste(rgba, mask=rgba.getchannel("A"))
            else:
                original = upright.convert("RGB")
            original.info.clear()
    except ImageInputError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageInputError("TOO_MANY_PIXELS", 413, "사진 크기가 너무 큼") from exc
    except (OSError, SyntaxError, ValueError) as exc:
        raise ImageInputError("DAMAGED_IMAGE", 400, "사진을 읽을 수 없음") from exc

    if max_side is None:
        return original, None, metadata

    detection = original.copy()
    detection.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

    return original, encode_original(detection), metadata


def prepare_img(data: bytes, max_side: int = 1280) -> tuple[Image.Image, bytes]:
    original, detection, _ = _prepare(data, max_side, False)
    return original, detection


def prepare_img_with_metadata(data: bytes, max_side: int = 1280) -> tuple[Image.Image, bytes, dict]:
    return _prepare(data, max_side, True)

def prepare_original(data: bytes) -> Image.Image:
    original, _, _ = _prepare(data, None, False)
    return original

# OCR 및 분류용 메모 영역 추출
def crop_memo(original, bounding_box, padding=0.15):
    bounds = get_crop_bounds(
        original, bounding_box, padding
    )
    return original.crop(bounds)

# Heatmap 오버레이용 좌표 계산
def get_crop_bounds(original, bounding_box, padding=0.15):
    left = bounding_box["left"]
    top = bounding_box["top"]
    width = bounding_box["width"]
    height = bounding_box["height"]

    image_width, image_height = original.size
    x1 = round(left * image_width)
    y1 = round(top * image_height)
    x2 = min(image_width, round((left + width) * image_width))
    y2 = min(image_height, round((top + height) * image_height))

    if x2 <= x1 or y2 <= y1:
        raise ValueError("메모 영역이 1픽셀보다 작음")

    if not isfinite(padding) or not 0 <= padding <= 1:
        raise ValueError("여백 비율은 0~1 범위여야 함")
    
    dx = round((x2 - x1) * padding)
    dy = round((y2 - y1) * padding)
    #크롭된 PIL Image 객체 대신 픽셀 좌표 튜플을 반환하도록 수정
    return (
        max(0, x1 - dx),
        max(0, y1 - dy),
        min(image_width, x2 + dx),
        min(image_height, y2 + dy),
    )

def restore_heatmap(original, bounding_box, heatmap_bytes):
    if heatmap_bytes is None:
        return None

    x1, y1, x2, y2 = get_crop_bounds(
        original, bounding_box, padding=0.15
    )

    with Image.open(BytesIO(heatmap_bytes)) as image:
        heatmap = image.convert("RGBA")

    heatmap = heatmap.resize(
        (x2 - x1, y2 - y1),
        Image.Resampling.BILINEAR
    )

    overlay = Image.new(
        "RGBA", original.size, (0, 0, 0, 0)
    )
    overlay.paste(heatmap, (x1, y1))

    return encode_memo(overlay)

# 원본 및 탐지 이미지 JPEG 인코딩
def encode_original(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()

# Azure 전송용으로 변환
def encode_memo(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()

# 저화질 이미지 검사
def low_quality(image: Image.Image, min_side: int, min_edge_variance: float) -> bool:
    if min(image.size) < max(3, min_side):
        return True
    gray = image.convert("L")
    gray.thumbnail((512, 512))
    if min(gray.size) < 3:
        return True
    edges = gray.filter(ImageFilter.FIND_EDGES)
    interior = edges.crop((1, 1, edges.width - 1, edges.height - 1))
    return ImageStat.Stat(interior).var[0] < min_edge_variance
