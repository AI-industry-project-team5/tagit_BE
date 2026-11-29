import logging
import os
from functools import lru_cache
from io import BytesIO
from math import isfinite
from pathlib import Path
from threading import Lock

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision import transforms
from torchvision.models import resnet18

logger = logging.getLogger(__name__)
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "tagit_b_best.pt"
SYNTHETIC_CLASS = 1
MODEL_LOCK = Lock()

# 임시 판정 기준: 검증 데이터로 결정한 뒤 변경
WEIGHT_A = 0.5
MEDIUM_THRESHOLD = 0.14
HIGH_THRESHOLD = 0.7

RESIZE = transforms.Resize(256)
CENTER_CROP = transforms.CenterCrop(224)
NORMALIZE = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ResNet18 모델 및 가중치 로드·캐싱
@lru_cache(maxsize=1)
def _load_model() -> nn.Module:
    path = Path(os.getenv("PYTORCH_MODEL_PATH") or MODEL_PATH)
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / path
    if not path.is_file():
        raise FileNotFoundError(f"모델 파일을 찾을 수 없음: {path}")
    model = resnet18(weights=None)
    model.fc = nn.Linear(512, 2)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    model.requires_grad_(True)
    return model

# 서버 시작 시 모델 사전 로드 지원
def load_model() -> nn.Module:
    with MODEL_LOCK:
        return _load_model()

# 전처리 및 Grad-CAM 역변환에 필요한 크기 반환
def preprocess(memo_bytes: bytes):
    with Image.open(BytesIO(memo_bytes)) as image:
        rgb = image.convert("RGB")
    original_size = rgb.size

    rgb.thumbnail((512, 512))
    buffer = BytesIO()
    rgb.info.clear()
    rgb.save(buffer, format="JPEG", quality=90)
    buffer.seek(0)

    with Image.open(buffer) as jpeg:
        resized = RESIZE(jpeg.convert("RGB"))

    width, height = resized.size

    left = int(round((width - 224) / 2.0))
    top = int(round((height - 224) / 2.0))
    tensor = NORMALIZE(CENTER_CROP(resized)).unsqueeze(0)
    return tensor, original_size, (width, height), (left, top)

# synthetic 클래스의 logit으로 Grad-CAM 계산
def generate_gradcam(logits, activation) -> torch.Tensor:
    gradients = torch.autograd.grad(
        logits[0, SYNTHETIC_CLASS], activation
    )[0]
    with torch.no_grad():
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activation).sum(dim=1, keepdim=True).relu()
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam = cam[0, 0]
        cam = cam - cam.min()
        maximum = cam.max()
        if not torch.isfinite(maximum).item():
            raise ValueError("Grad-CAM contains non-finite values")
        if maximum.item() > 0:
            cam = cam / maximum
        return cam

# 메모 크롭과 같은 크기의 투명 PNG 레이어 (미관측 영역은 투명)
def _heatmap_png(cam, original_size, resized_size, crop_offset) -> bytes:
    values = cam.detach().cpu().numpy()
    # 간단한 jet 계열 컬러맵: 낮은 활성은 파랑, 높은 활성은 빨강.
    red = np.clip(1.5 - np.abs(4 * values - 3), 0, 1)
    green = np.clip(1.5 - np.abs(4 * values - 2), 0, 1)
    blue = np.clip(1.5 - np.abs(4 * values - 1), 0, 1)
    rgba = np.stack((red, green, blue, 0.55 * values), axis=-1)
    patch = Image.fromarray(np.rint(rgba * 255).astype(np.uint8), mode="RGBA")
    layer = Image.new("RGBA", resized_size, (0, 0, 0, 0))
    layer.paste(patch, crop_offset)
    layer = layer.resize(original_size, Image.Resampling.BILINEAR)
    with BytesIO() as output:
        layer.save(output, format="PNG")
        return output.getvalue()

# 크롭된 메모 이미지의 AI 합성 여부 분석
def predict(memo_bytes: bytes) -> dict:
    tensor, original_size, resized_size, crop_offset = preprocess(memo_bytes)
    cam = None
    with MODEL_LOCK, torch.enable_grad():
        model = _load_model()
        captured = []

        def capture(_module, _inputs, output):
            captured.append(output)

        handle = model.layer4[-1].register_forward_hook(capture)
        try:
            logits = model(tensor)
            ai_score = torch.softmax(logits.detach(), dim=1)[0, SYNTHETIC_CLASS].item()
            _validate_score(ai_score, "ai_score")
            try:
                cam = generate_gradcam(logits, captured[0])
            except Exception:
                logger.exception("Grad-CAM generation failed")
        finally:
            handle.remove()
            captured.clear()

    heatmap = None
    if cam is not None:
        try:
            heatmap = _heatmap_png(cam, original_size, resized_size, crop_offset)
        except Exception:
            logger.exception("Grad-CAM PNG encoding failed")
    return {"ai_score": ai_score, "heatmap": heatmap}


def _validate_score(score: float, name: str) -> float:
    score = float(score)
    if not isfinite(score) or not 0 <= score <= 1:
        raise ValueError(f"{name} must be between 0 and 1")
    return score

# A, B 종합 점수
def calculate_probability(a_score: float, ai_score: float, *, w: float = WEIGHT_A) -> float:
    a_score = _validate_score(a_score, "a_score")
    ai_score = _validate_score(ai_score, "ai_score")
    w = _validate_score(w, "weight_a")
    return w * a_score + (1 - w) * ai_score


def determine_risk(probability: float, *, medium: float = MEDIUM_THRESHOLD,
                   high: float = HIGH_THRESHOLD) -> str:
    probability = _validate_score(probability, "probability")
    medium = _validate_score(medium, "medium_threshold")
    high = _validate_score(high, "high_threshold")
    if medium >= high:
        raise ValueError("medium_threshold must be smaller than high_threshold")
    if probability >= high:
        return "HIGH"
    if probability >= medium:
        return "MEDIUM"
    return "LOW"