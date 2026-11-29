import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# 라우터 및 서비스 import 전에 환경변수 로드
load_dotenv(Path(__file__).resolve().parent / ".env")

# 사용자 API 라우터 import
from routers.image_router import router as image_router
from routers.search_router import router as search_router
from routers.share_router import router as share_router

# 관리자 API 라우터 import
from routers.admin_router import router as admin_router

# FastAPI 앱 생성
app = FastAPI(
    title="TAG:IT API",
    version="1.0.0"
)

# 프론트엔드 접속 허용 주소 설정
origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:3000,"
        "http://127.0.0.1:3000,"
        "http://localhost:5173,"
        "http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]

# CORS 미들웨어 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# 사용자 API 라우터 등록
API_PREFIX = "/api/v1"
app.include_router(image_router, prefix=API_PREFIX)
app.include_router(search_router, prefix=API_PREFIX)
app.include_router(share_router, prefix=API_PREFIX)

# 관리자 API 라우터 등록
app.include_router(admin_router)


# 서버 실행 상태 확인
@app.get("/", tags=["health"])
def health_check():
    return {
        "success": True,
        "message": "TAG:IT API is running."
    }