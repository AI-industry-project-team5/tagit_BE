import os
import logging
from functools import lru_cache
from math import isfinite

from dotenv import load_dotenv
from azure.cognitiveservices.vision.customvision.prediction import CustomVisionPredictionClient
from msrest.authentication import ApiKeyCredentials
from azure.ai.vision.imageanalysis import ImageAnalysisClient
from azure.ai.vision.imageanalysis.models import DetectedTextWord
from azure.core.credentials import AzureKeyCredential

from .image_processor import crop_memo, encode_memo, low_quality, restore_heatmap
from .classifier import (predict, calculate_probability, determine_risk,)

load_dotenv()

logger = logging.getLogger(__name__)

# 1. 메모 탐지 클래스 
class AzureMemoDetector:
    """Azure Custom Vision을 호출해 가장 확률이 높은 메모 1개의 Bounding Box값을 반환하는 클래스"""

    def __init__(self):
        # .env에 정의된 메모 탐지(Object Detection) 전용 환경변수 로드
        endpoint = os.getenv("AZURE_DETECTION_ENDPOINT")
        prediction_key = os.getenv("AZURE_DETECTION_KEY")
        self.project_id = os.getenv("AZURE_DETECTION_PROJECT_ID") 
        self.published_name = os.getenv("AZURE_DETECTION_PUBLISHED_NAME")

        if not all([endpoint, prediction_key, self.project_id, self.published_name]):
            raise ValueError(
                "Azure 메모 탐지 환경변수(AZURE_DETECTION_*)가 누락되었습니다. .env 파일을 확인해주세요."
            )

        # Custom Vision 예측 API 인증 정보 및 클라이언트 초기화
        credentials = ApiKeyCredentials(in_headers={"Prediction-key": prediction_key})
        self.predictor = CustomVisionPredictionClient(endpoint, credentials)

    def get_boundingbox(self, image_bytes: bytes, threshold: float = 0.7
        ) -> tuple[dict[str, float], float] | tuple[None, None]:
        """
        전처리된 이미지를 받아 가장 신뢰도가 높은 메모 1개의 Bounding Box 정보를 반환합니다.

        Args:
            image_bytes: prepare_img()에서 반환된 탐지용 이미지 바이트
            threshold: 최소 신뢰도 임계값 (기본값 0.7)

        Returns:
            tuple[dict[str, float], float] | tuple[None, None]:
                탐지된 메모가 있으면 (bounding_box_dict, probability) 튜플,
                기준치를 넘는 객체가 없으면 (None, None)
        """
        # Custom Vision 모델을 호출하여 이미지 내 객체 탐지 수행
        results = self.predictor.detect_image(
            project_id=self.project_id,
            published_name=self.published_name,
            image_data=image_bytes
        )

        # 임계값(threshold) 이상인 예측 결과만 필터링
        valid_predictions = [
            pred for pred in results.predictions if pred.probability >= threshold
        ]

        # 탐지된 메모가 하나도 없으면 None 반환
        if not valid_predictions:
            return None, None

        # 확률(probability)이 가장 높은 객체 1개 선택
        best_pred = max(valid_predictions, key=lambda p: p.probability)
        box = best_pred.bounding_box

        # 바운딩 박스 검증
        left = float(box.left)
        top = float(box.top)
        width = float(box.width)
        height = float(box.height)

        if not all(isfinite(v) for v in (left, top, width, height)):
            raise ValueError("메모 영역 좌표가 올바르지 않음")

        if width <= 0 or height <= 0:
            raise ValueError("메모 영역 크기가 올바르지 않음")

        # 이미지 범위를 벗어난 좌표 보정
        right = min(1.0, left + width)
        bottom = min(1.0, top + height)
        left = max(0.0, left)
        top = max(0.0, top)

        if right <= left or bottom <= top:
            raise ValueError("메모 영역이 이미지 범위를 벗어남")

        bbox = {
            "left": left,
            "top": top,
            "width": right - left,
            "height": bottom - top
        }

        return bbox, best_pred.probability
        
# 2. OCR 클래스
class AzureOcrService:
    """Azure AI Vision Image Analysis 동기식 OCR 클래스"""
    
    def __init__(self, min_confidence: float = 0.5, min_height_ratio: float = 0.3):
        # .env에 정의된 OCR 전용 환경변수(엔드포인트 및 구독 키) 로드
        endpoint = os.getenv("AZURE_OCR_ENDPOINT")
        ocr_key = os.getenv("AZURE_OCR_KEY")
        
        if not all([endpoint, ocr_key]):
            raise ValueError("Azure OCR 환경변수(AZURE_OCR_*)가 누락되었습니다.")

        # 동기식 이미지 분석(OCR) 클라이언트 초기화 
        self.client = ImageAnalysisClient(
            endpoint=endpoint,
            credential=AzureKeyCredential(ocr_key)
        )
        # 신뢰도 및 높이 필터링 임계값 설정
        self.min_confidence = min_confidence
        self.min_height_ratio = min_height_ratio
        
    @staticmethod
    def _get_word_height(word: DetectedTextWord) -> float:
        """단어의 bounding_polygon으로부터 높이(y축 범위)를 계산합니다."""
        if not word.bounding_polygon:
            return 0.0
        ys = [point.y for point in word.bounding_polygon]
        return float(max(ys) - min(ys))

    def extract_text(self, cropped_image_bytes: bytes) -> str:
        """
        크롭된 이미지 바이트를 받아 텍스트를 추출하고 합쳐서 반환합니다.
        
        Args:
            cropped_image_bytes: 크롭된 메모 이미지 바이트

        Returns:
            str: 추출된 전체 텍스트
        """
        # Read 기능(OCR)을 지정하여 동기식 이미지 분석 API 호출
        result = self.client.analyze(
            image_data=cropped_image_bytes,
            visual_features=["Read"]
        )

        # OCR 결과나 블록이 없으면 빈 문자열 반환
        if not (result.read and result.read.blocks):
            return ""

        # 전체 감지된 단어를 수집하여 평균 높이 계산
        all_words = [
            word
            for block in result.read.blocks
            for line in block.lines
            for word in line.words
        ]

        if not all_words:
            return ""

        heights = [self._get_word_height(w) for w in all_words]
        avg_height = sum(heights) / len(heights)
        height_threshold = avg_height * self.min_height_ratio

        extracted_text_lines = []

        # 분석 결과에서 텍스트 블록, 라인, 단어를 순회하며 조건에 맞는 단어만 수집
        for block in result.read.blocks:
            for line in block.lines:
                valid_words = []
                for word in line.words:
                    word_height = self._get_word_height(word)
                    is_low_confidence = word.confidence < self.min_confidence
                    is_too_small = word_height < height_threshold

                    # 신뢰도가 기준 미만이거나 높이가 평균의 일정 비율 미만이면 제외
                    if not (is_low_confidence or is_too_small):
                        valid_words.append(word.text)

                # 유효한 단어가 남아 있는 라인만 공백으로 합쳐 추가
                if valid_words:
                    extracted_text_lines.append(" ".join(valid_words))

        # 추출된 줄 바꿈 단위의 텍스트들을 하나의 문자열로 결합하여 반환
        return "\n".join(extracted_text_lines)

# 3. 메모 분류 클래스
class AzureMemoClassifier:
    """Azure Custom Vision Image Classification을 사용하여 메모 이미지의 real/fake 여부를 판별하는 클래스"""
    def __init__(self):
        endpoint = os.getenv("AZURE_CLASSIFY_ENDPOINT")
        prediction_key = os.getenv("AZURE_CLASSIFY_KEY")
        self.project_id = os.getenv("AZURE_CLASSIFY_PROJECT_ID")
        self.published_name = os.getenv("AZURE_CLASSIFY_PUBLISHED_NAME")

        if not all([endpoint, prediction_key, self.project_id, self.published_name]):
            raise ValueError("Azure 메모 분류 환경변수(AZURE_CLASSIFY_*)가 누락되었습니다. .env 파일을 확인해주세요.")

        # Custom Vision 분류 예측 API 인증 정보 및 클라이언트 초기화
        credentials = ApiKeyCredentials(in_headers={"Prediction-key": prediction_key})
        self.predictor = CustomVisionPredictionClient(endpoint, credentials)

    def classify_memo(self, cropped_image_bytes: bytes) -> float:
        """
        크롭된 메모 이미지를 받아 분류 모델을 통해 합성일 확률을 반환합니다.

        Args:
            cropped_image_bytes: 크롭된 메모 이미지 바이트

        Returns:
            float: ai 태그일 확률 (0.0 ~ 1.0)
        """
        # 이미지 분류(Classification) 모델 호출
        results = self.predictor.classify_image(
            project_id=self.project_id,
            published_name=self.published_name,
            image_data=cropped_image_bytes
        )

        # 예측 결과 중 태그 이름이 'ai'인 것의 확률을 찾아 반환
        for pred in results.predictions:
            if pred.tag_name.strip().lower() == "ai_generated":
                return pred.probability

        # ai 태그 미발견 시 분류 오류 발생
        raise RuntimeError("분류 모델에서 ai 태그를 찾을 수 없음")

# 기존 방식: OCR 환경변수에 문제 -> 모듈 전체의 초기화가 실패 -> 메모 탐지와 분류도 불가능
@lru_cache(maxsize=1)
def get_memo_detector():
    return AzureMemoDetector()


@lru_cache(maxsize=1)
def get_ocr_service():
    return AzureOcrService()


@lru_cache(maxsize=1)
def get_memo_classifier():
    return AzureMemoClassifier()

# 메모 분석 함수
def analyze_memo(prepared, *, progress=None, min_photo_side=160, min_memo_side=32, min_edge_variance=4.0) -> dict:
    if progress:
        progress("DETECTION")

    # 라우터에서 전처리한 이미지 및 메타데이터
    original, detection_bytes, metadata = prepared

    result = {"riskLevel": "HOLD", "probability": None, "reason": "LOW_QUALITY", "overlayImageUrl": None}

    scores = {"detection": None, "classification": None, "pytorch": None}

    analysis = {"status": "COMPLETED", "metadata": metadata, "boundingBox": None,
                "ocrText": None, "ocrStatus": "SKIPPED", "probability": scores,
                "croppedImageBytes": None, "heatmapImageBytes": None, "result": result}

    # 전체 사진 품질 검사
    if low_quality(original, min_photo_side, min_edge_variance):
        return analysis

    # 메모 탐지 및 탐지 신뢰도 저장
    box, detection_probability = get_memo_detector().get_boundingbox(detection_bytes)
    scores["detection"] = detection_probability

    if box is None:
        result["reason"] = "NO_MEMO"
        return analysis

    # 메모 영역 크기 검사
    if min(box["width"] * original.width, box["height"] * original.height) < min_memo_side:
        return analysis

    # 여백을 제외한 메모 영역 품질 검사
    if low_quality(crop_memo(original, box, padding=0), min_memo_side, min_edge_variance):
        return analysis

    memo_bytes = encode_memo(crop_memo(original, box, padding=0.15))

    analysis["boundingBox"] = box
    analysis["croppedImageBytes"] = memo_bytes

    # OCR
    if progress:
        progress("OCR")

    try:
        text = get_ocr_service().extract_text(memo_bytes).strip()
    except Exception:
        logger.exception("메모 OCR 처리 실패")
        analysis["ocrStatus"] = "FAILED"
    else:
        analysis["ocrText"] = text or None
        analysis["ocrStatus"] = "COMPLETED" if text else "NO_TEXT"

    if progress:
        progress("CLASSIFICATION")

    # A: Custom Vision
    a_score = get_memo_classifier().classify_memo(memo_bytes)

    # B: PyTorch
    b_result = predict(memo_bytes)
    b_score = b_result["ai_score"]

    # 개별 점수 저장
    scores["classification"] = a_score
    scores["pytorch"] = b_score

    # 최종 종합 점수
    probability = calculate_probability(a_score, b_score)
    risk = determine_risk(probability)

    # Grad-CAM 결과
    try:
        analysis["heatmapImageBytes"] = restore_heatmap(original, box, b_result["heatmap"])
    except Exception:
        logger.exception("Heatmap restoration failed")
        analysis["heatmapImageBytes"] = None

    result.update(
        riskLevel=risk,
        probability=probability,
        reason=None
    )

    return analysis