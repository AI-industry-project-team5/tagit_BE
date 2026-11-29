from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

from routers.router_support import ContractRoute
from services import admin_service
from services.admin_service import AdminJobNotFoundError, AdminValidationError

# ==============================================================================
# 관리자 라우터 설정 (Base URL: /api/v1/admin)
# ==============================================================================
router = APIRouter(
    prefix="/api/v1/admin",
    tags=["admin"],
    route_class=ContractRoute,
)


def _admin_error(status_code: int, error_code: str, message: str) -> JSONResponse:
    """관리자 API 공통 에러 응답 포맷 반환"""
    return JSONResponse(
        status_code=status_code,
        content={
            "error_code": error_code,
            "message": message,
        },
    )


# ==============================================================================
# 대시보드 엔드포인트
# ==============================================================================
@router.get("/dashboard")
def dashboard(
    period: str = Query(default="7d"),
):
    """기간별 분석 요약 통계 및 최근 AI 의심/실제 추정 항목 조회"""
    try:
        return admin_service.get_dashboard(period=period)
    except AdminValidationError as exc:
        return _admin_error(422, "INVALID_PARAMETER", exc.message)
    except Exception:
        return _admin_error(500, "INTERNAL_SERVER_ERROR", "서버 내부 오류가 발생했습니다.")


# ==============================================================================
# 이미지 목록 엔드포인트
# ==============================================================================
@router.get("/images")
def images(
    category: str = Query(default="ai_suspected"),
    period: str = Query(default="7d"),
    q: str | None = Query(default=None),
    sort: str = Query(default="ai_score_desc"),
    page: int = Query(default=1),
    size: int = Query(default=8),
):
    """판정 결과 카테고리별 이미지 목록 필터링·검색·정렬·페이지네이션 조회"""
    try:
        return admin_service.get_images(
            category=category,
            period=period,
            q=q,
            sort=sort,
            page=page,
            size=size,
        )
    except AdminValidationError as exc:
        return _admin_error(422, "INVALID_PARAMETER", exc.message)
    except Exception:
        return _admin_error(500, "INTERNAL_SERVER_ERROR", "서버 내부 오류가 발생했습니다.")


# ==============================================================================
# 이미지 분석 상세 엔드포인트
# ==============================================================================
@router.get("/images/{job_id}")
def image_detail(job_id: str):
    """단일 분석 작업(job_id 또는 id)의 상세 분석 결과 조회"""
    try:
        return admin_service.get_image_detail(job_id)
    except AdminValidationError as exc:
        return _admin_error(422, "INVALID_PARAMETER", exc.message)
    except AdminJobNotFoundError as exc:
        return _admin_error(404, "JOB_NOT_FOUND", exc.message)
    except Exception:
        return _admin_error(500, "INTERNAL_SERVER_ERROR", "서버 내부 오류가 발생했습니다.")