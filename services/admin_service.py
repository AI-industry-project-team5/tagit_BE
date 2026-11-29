import json
import re
from datetime import timedelta
from uuid import UUID

from db.connection import open_db
from routers.router_support import iso_utc, make_read_url, now_utc

# ==============================================================================
# 커스텀 예외 정의 (라우터에서 HTTP 상태 코드 및 error_code로 변환)
# ==============================================================================
class AdminValidationError(Exception):
    """입력 파라미터나 식별자 형식이 잘못된 경우 발생"""

    def __init__(self, message: str = "요청 파라미터가 올바르지 않습니다."):
        super().__init__(message)
        self.message = message


class AdminJobNotFoundError(Exception):
    """조회 대상 분석 작업이 존재하지 않는 경우 발생"""

    def __init__(self, message: str = "해당 분석 작업을 찾을 수 없습니다."):
        super().__init__(message)
        self.message = message


# ==============================================================================
# 날짜·비율·스토리지 URL·JSONB·검색어 파싱 유틸리티
# ==============================================================================
def _period_start(period: str):
    """조회 기간(today, 7d, all)에 따른 시작 시각(UTC) 계산"""
    now = now_utc()
    if period == "today":
        return now.replace(hour=0, minute=0, second=0, microsecond=0)
    if period == "7d":
        return now - timedelta(days=7)
    if period == "all":
        return None
    raise AdminValidationError("period는 today, 7d, all 중 하나여야 합니다.")


def _ratio(part: int, total: int) -> float:
    """전체 대비 비율(%)을 소수점 첫째 자리까지 계산"""
    if total <= 0:
        return 0.0
    return round((part / total) * 100, 1)


def _safe_read_url(blob_name: str | None) -> str | None:
    """Azure Blob 읽기 전용 SAS URL 발급 (없거나 실패 시 None 반환)"""
    if not blob_name:
        return None
    try:
        return make_read_url(blob_name)
    except Exception:
        return None


def _parse_jsonb(value) -> dict:
    """analysis_detail JSONB 컬럼을 dict 형태로 안전하게 파싱"""
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _parse_search_query(q: str | None) -> tuple[int | None, str | None, str | None]:
    """
    검색어 q 파싱:
    - #A-3921, A-3921, 3921 -> 정수 id (3921)
    - UUID 문자열 -> 정확한 job_id
    - 그 외 문자열 -> job_id 부분 일치 검색어
    """
    if not q:
        return None, None, None

    cleaned = q.strip()
    if not cleaned:
        return None, None, None

    try:
        uid = UUID(cleaned)
        return None, str(uid), None
    except ValueError:
        pass

    m = re.fullmatch(r"#?A-(\d+)", cleaned, flags=re.IGNORECASE)
    if m:
        return int(m.group(1)), None, None

    if cleaned.isdigit():
        return int(cleaned), None, None

    return None, None, cleaned


def _parse_identifier(identifier: str) -> tuple[int | None, str | None]:
    """상세 조회 경로 파라미터(id 또는 job_id UUID) 검증 및 파싱"""
    raw = identifier.strip()
    m = re.fullmatch(r"#?A-(\d+)", raw, flags=re.IGNORECASE)
    if m:
        return int(m.group(1)), None
    if raw.isdigit():
        return int(raw), None
    try:
        uid = UUID(raw)
        return None, str(uid)
    except ValueError as exc:
        raise AdminValidationError("유효하지 않은 작업 식별자입니다.") from exc


# ==============================================================================
# 1. 대시보드 요약 및 최근 이미지 조회 (GET /api/v1/admin/dashboard)
# ==============================================================================
def get_dashboard(period: str = "7d") -> dict:
    """
    완료(COMPLETED)된 분석 작업 기준으로 기간별 요약 통계와
    최근 AI 의심 / 실제 추정 항목 목록(각 최대 4개)을 조회합니다.
    """
    start_at = _period_start(period)

    where_clauses = ["status = 'COMPLETED'"]
    params: list = []
    if start_at is not None:
        where_clauses.append("completed_at >= %s")
        params.append(start_at)

    where_sql = " AND ".join(where_clauses)

    # 전체 및 AI 합성 의심(MEDIUM/HIGH) / 실제 추정(LOW) 건수 집계
    summary_sql = f"""
        SELECT
            COUNT(*) AS total_count,
            COUNT(*) FILTER (WHERE risk_level IN ('MEDIUM', 'HIGH')) AS ai_suspected_count,
            COUNT(*) FILTER (WHERE risk_level = 'LOW') AS real_estimated_count
        FROM analysis_jobs
        WHERE {where_sql}
    """

    # 최근 AI 의심 항목 조회 (최대 4개)
    recent_ai_sql = f"""
        SELECT id, job_id, original_blob_name, probability
        FROM analysis_jobs
        WHERE {where_sql} AND risk_level IN ('MEDIUM', 'HIGH')
        ORDER BY completed_at DESC NULLS LAST, id DESC
        LIMIT 4
    """

    # 최근 실제 촬영 추정 항목 조회 (최대 4개)
    recent_real_sql = f"""
        SELECT id, job_id, original_blob_name, probability
        FROM analysis_jobs
        WHERE {where_sql} AND risk_level = 'LOW'
        ORDER BY completed_at DESC NULLS LAST, id DESC
        LIMIT 4
    """

    with open_db() as conn:
        with conn.cursor() as cur:
            cur.execute(summary_sql, params)
            summary_row = cur.fetchone() or {}

            cur.execute(recent_ai_sql, params)
            ai_rows = cur.fetchall()

            cur.execute(recent_real_sql, params)
            real_rows = cur.fetchall()

    total_count = int(summary_row.get("total_count") or 0)
    ai_count = int(summary_row.get("ai_suspected_count") or 0)
    real_count = int(summary_row.get("real_estimated_count") or 0)

    recent_ai_suspected = [
        {
            "id": int(r["id"]),
            "job_id": str(r["job_id"]),
            "thumbnail_url": _safe_read_url(r.get("original_blob_name")),
            "probability": float(r["probability"]) if r.get("probability") is not None else None,
        }
        for r in ai_rows
    ]

    recent_real_estimated = [
        {
            "id": int(r["id"]),
            "job_id": str(r["job_id"]),
            "thumbnail_url": _safe_read_url(r.get("original_blob_name")),
            "probability": float(r["probability"]) if r.get("probability") is not None else None,
        }
        for r in real_rows
    ]

    return {
        "period": period,
        "summary": {
            "total_count": total_count,
            "ai_suspected_count": ai_count,
            "ai_suspected_ratio": _ratio(ai_count, total_count),
            "real_estimated_count": real_count,
            "real_estimated_ratio": _ratio(real_count, total_count),
        },
        "recent_ai_suspected": recent_ai_suspected,
        "recent_real_estimated": recent_real_estimated,
    }


# ==============================================================================
# 2. 판정 결과별 이미지 목록 조회 (GET /api/v1/admin/images)
# ==============================================================================
def get_images(
    *,
    category: str = "ai_suspected",
    period: str = "7d",
    q: str | None = None,
    sort: str = "ai_score_desc",
    page: int = 1,
    size: int = 8,
) -> dict:
    """
    카테고리·기간·검색어·정렬·페이지네이션 조건에 맞춰
    분석 완료 이미지 목록과 집계 카운트를 반환합니다.
    """
    if category not in ("ai_suspected", "real_estimated"):
        raise AdminValidationError("category는 ai_suspected 또는 real_estimated여야 합니다.")
    if page < 1 or size < 1 or size > 100:
        raise AdminValidationError("page는 1 이상, size는 1~100 범위여야 합니다.")

    start_at = _period_start(period)
    parsed_id, parsed_uuid, parsed_like = _parse_search_query(q)

    # 기간 및 검색어 공통 필터 조건 구성
    base_clauses = ["status = 'COMPLETED'"]
    base_params: list = []
    if start_at is not None:
        base_clauses.append("completed_at >= %s")
        base_params.append(start_at)

    if q and q.strip():
        if parsed_id is not None:
            base_clauses.append("id = %s")
            base_params.append(parsed_id)
        elif parsed_uuid is not None:
            base_clauses.append("job_id = %s")
            base_params.append(parsed_uuid)
        elif parsed_like is not None:
            base_clauses.append("CAST(job_id AS TEXT) ILIKE %s")
            base_params.append(f"%{parsed_like}%")

    base_where = " AND ".join(base_clauses)

    # 현재 기간/검색 조건 기준 카테고리별 집계
    counts_sql = f"""
        SELECT
            COUNT(*) AS total_count,
            COUNT(*) FILTER (WHERE risk_level IN ('MEDIUM', 'HIGH')) AS ai_suspected_count,
            COUNT(*) FILTER (WHERE risk_level = 'LOW') AS real_estimated_count
        FROM analysis_jobs
        WHERE {base_where}
    """

    # 선택된 탭(category) 필터 및 정렬 기준 매핑
    category_clause = (
        "risk_level IN ('MEDIUM', 'HIGH')"
        if category == "ai_suspected"
        else "risk_level = 'LOW'"
    )

    sort_map = {
        "ai_score_desc": "probability DESC NULLS LAST, created_at DESC",
        "ai_score_asc": "probability ASC NULLS LAST, created_at DESC",
        "created_at_desc": "created_at DESC",
        "created_at_asc": "created_at ASC",
    }
    if sort not in sort_map:
        raise AdminValidationError(
            "sort는 ai_score_desc, ai_score_asc, created_at_desc, created_at_asc 중 하나여야 합니다."
        )

    full_where = f"{base_where} AND {category_clause}"
    offset = (page - 1) * size

    list_sql = f"""
        SELECT
            id,
            job_id,
            original_blob_name,
            probability,
            edit_status,
            ocr_status,
            metadata_status,
            completed_at
        FROM analysis_jobs
        WHERE {full_where}
        ORDER BY {sort_map[sort]}
        LIMIT %s OFFSET %s
    """

    with open_db() as conn:
        with conn.cursor() as cur:
            cur.execute(counts_sql, base_params)
            counts_row = cur.fetchone() or {}

            cur.execute(list_sql, [*base_params, size, offset])
            rows = cur.fetchall()

    total_count = int(counts_row.get("total_count") or 0)
    ai_count = int(counts_row.get("ai_suspected_count") or 0)
    real_count = int(counts_row.get("real_estimated_count") or 0)

    category_count = ai_count if category == "ai_suspected" else real_count
    total_pages = (category_count + size - 1) // size if category_count > 0 else 0

    items = [
        {
            "id": int(r["id"]),
            "job_id": str(r["job_id"]),
            "thumbnail_url": _safe_read_url(r.get("original_blob_name")),
            "probability": float(r["probability"]) if r.get("probability") is not None else None,
            "edit_status": r.get("edit_status") or "UNKNOWN",
            "ocr_status": r.get("ocr_status") or "SKIPPED",
            "metadata_status": r.get("metadata_status") or "NONE",
            "completed_at": iso_utc(r["completed_at"]) if r.get("completed_at") is not None else None,
        }
        for r in rows
    ]

    return {
        "period": period,
        "category": category,
        "counts": {
            "total_count": total_count,
            "ai_suspected_count": ai_count,
            "real_estimated_count": real_count,
            "category_ratio": _ratio(category_count, total_count),
        },
        "pagination": {
            "page": page,
            "size": size,
            "total_items": category_count,
            "total_pages": total_pages,
        },
        "items": items,
    }


# ==============================================================================
# 3. 이미지 분석 상세 결과 조회 (GET /api/v1/admin/images/{job_id})
# ==============================================================================
def get_image_detail(identifier: str) -> dict:
    """
    식별자(id 또는 job_id)로 단일 분석 작업의 상세 메타데이터,
    바운딩 박스, OCR 텍스트, 판정 결과, 세부 확률 점수를 조회합니다.
    """
    parsed_id, parsed_uuid = _parse_identifier(identifier)

    where_sql = "id = %s" if parsed_id is not None else "job_id = %s"
    param = parsed_id if parsed_id is not None else parsed_uuid

    sql = f"""
        SELECT
            id,
            job_id,
            current_step,
            status,
            original_blob_name,
            heatmap_blob_name,
            edit_status,
            risk_level,
            probability,
            reason,
            ocr_status,
            analysis_detail,
            completed_at
        FROM analysis_jobs
        WHERE {where_sql}
    """

    with open_db() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, [param])
            row = cur.fetchone()

    if not row:
        raise AdminJobNotFoundError()

    detail_json = _parse_jsonb(row.get("analysis_detail"))
    metadata = detail_json.get("metadata") if isinstance(detail_json.get("metadata"), dict) else {}
    prob_detail = (
        detail_json.get("probability")
        if isinstance(detail_json.get("probability"), dict)
        else {}
    )

    completed_at_str = None
    if row.get("completed_at") is not None:
        completed_at_str = f"{row['completed_at'].astimezone().strftime('%Y-%m-%d %H:%M')} 분석"

    return {
        "id": int(row["id"]),
        "job_id": str(row["job_id"]),
        "step": row.get("current_step") or "CLASSIFICATION",
        "status": row["status"],
        "data": {
            "completedAt": completed_at_str,
            "originalImageUrl": _safe_read_url(row.get("original_blob_name")),
            "metadata": {
                "device": metadata.get("device"),
                "capturedAt": metadata.get("capturedAt"),
                "editStatus": metadata.get("editStatus") or row.get("edit_status") or "UNKNOWN",
            },
            "boundingBox": detail_json.get("boundingBox"),
            "ocrText": detail_json.get("ocr_text") or detail_json.get("ocrText"),
            "result": {
                "riskLevel": row.get("risk_level"),
                "probability": float(row["probability"]) if row.get("probability") is not None else None,
                "overlayImageUrl": _safe_read_url(row.get("heatmap_blob_name")),
                "reason": row.get("reason"),
            },
            "ocrStatus": row.get("ocr_status") or "SKIPPED",
            "detail": {
                "detection": prob_detail.get("detection"),
                "classification": prob_detail.get("classification"),
                "pytorch": prob_detail.get("pytorch"),
            },
        },
    }