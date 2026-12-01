import asyncio
import json
import logging
from math import isfinite
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, File, Request, UploadFile
from fastapi.responses import StreamingResponse
from psycopg.types.json import Jsonb
from starlette.concurrency import run_in_threadpool
from azure.core.exceptions import AzureError, ServiceRequestError, ServiceResponseError
from msrest.exceptions import ClientRequestError, HttpOperationError
from requests.exceptions import RequestException, Timeout

from services.image_processor import ImageInputError, prepare_img_with_metadata, encode_original
from services.job_issuer import generate_job_id
from .router_support import (
    open_db, upload_original, delete_original, make_read_url, now_utc, iso_utc,
    normalize_edit, parse_job_id, error_response, not_found, internal_error, ContractRoute,
)

# 분석 라우터 설정 및 업로드 제한
router = APIRouter(prefix='/images', tags=['images'], route_class=ContractRoute)
logger = logging.getLogger(__name__)
MAX_BYTES = 10_000_000
POLL_SECONDS = 0.5
# SSE 단계별 진행 메시지
MESSAGES = {
    'DETECTION': '메모 영역을 탐지하는 중입니다.',
    'OCR': 'OCR을 진행하는 중입니다.',
    'CLASSIFICATION': '이미지 합성 여부를 판별하는 중입니다.',
}


# 분석 작업 최초 등록 및 DB 저장
def _create_job(job_id, blob_name):
    with open_db() as db:
        db.execute('''INSERT INTO analysis_jobs
            (job_id, status, current_step, original_blob_name, edit_status, ocr_status, analysis_detail)
            VALUES (%s, 'IN_PROGRESS', 'DETECTION', %s, 'UNKNOWN', 'SKIPPED', %s)''',
            (job_id, blob_name, Jsonb({'step': 'DETECTION', 'progress': ['DETECTION']})))


# jobId 기준 분석 작업 조회
def _get_job(job_id):
    with open_db() as db:
        return db.execute('''SELECT job_id, status, current_step, completed_at, original_blob_name,
            cropped_blob_name, heatmap_blob_name, edit_status, risk_level, probability, reason,
            ocr_status, metadata_status, analysis_detail, error_message
            FROM analysis_jobs WHERE job_id = %s''', (job_id,)).fetchone()


# 분석 진행 단계 및 이력 갱신
def _progress(job_id, step, history):
    with open_db() as db:
        db.execute('''UPDATE analysis_jobs SET current_step = %s, analysis_detail = %s
            WHERE job_id = %s AND status = 'IN_PROGRESS' ''',
            (step, Jsonb({'step': step, 'progress': history}), job_id))


# 분석 완료 및 DB 저장
def _complete(job_id, analysis, step, history, cropped_blob_name=None, heatmap_blob_name=None):
    # 최종 위험도, 종합 점수 및 판단 보류 사유 추출
    result = analysis['result']
    risk = result['riskLevel']
    probability = result['probability']
    reason = result['reason']

    # 메타데이터 및 편집 이력
    metadata = dict(analysis['metadata'])
    edit_status = metadata.get('editStatus', 'UNKNOWN')
    metadata_status = metadata.get('metadataStatus', 'NONE')

    # 관리자 상세 조회용 모델별 점수 초기화
    model_scores = analysis.get('probability') or {}
    scores = {
        'detection': model_scores.get('detection'),
        'classification': None,
        'pytorch': None,
    }

    # 메모 미탐지·저화질 판단 보류 처리
    if risk == 'HOLD':
        if reason not in ('NO_MEMO', 'LOW_QUALITY'):
            raise ValueError('Invalid HOLD reason')
        probability, box, text, ocr_status = None, None, None, 'SKIPPED'
        cropped_blob_name = heatmap_blob_name = None
    else:
        # 정상 분석 결과 및 종합 점수 검증
        if risk not in ('LOW', 'MEDIUM', 'HIGH') or probability is None:
            raise ValueError('Invalid classification result')
        probability = float(probability)
        if not isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError('Invalid probability')
        reason = None
        box = analysis['boundingBox']
        text = analysis['ocrText']
        ocr_status = analysis['ocrStatus']

        # 메모 영역 좌표 유효성 검사
        if not isinstance(box, dict):
            raise ValueError('Invalid bounding box')
        left, top, width, height = (float(box[k]) for k in ('left', 'top', 'width', 'height'))
        if not (all(isfinite(v) for v in (left, top, width, height))
                and 0 <= left <= 1 and 0 <= top <= 1
                and 0 < width <= 1 and 0 < height <= 1
                and left + width <= 1 + 1e-9 and top + height <= 1 + 1e-9):
            raise ValueError('Invalid bounding box')
        box = dict(left=left, top=top, width=width, height=height)
        # OCR 상태 및 A·B 개별 점수 검증
        if ocr_status not in ('COMPLETED', 'NO_TEXT', 'FAILED'):
            raise ValueError('Invalid OCR status')
        scores['classification'] = model_scores.get('classification')
        scores['pytorch'] = model_scores.get('pytorch')
        if any(scores[k] is None for k in ('detection', 'classification', 'pytorch')):
            raise ValueError('Missing model score: detection, classification or pytorch')
        if not cropped_blob_name:
            raise ValueError('Missing cropped image')

    # 모델별 점수 범위 검증
    for key, value in scores.items():
        if value is not None:
            value = float(value)
            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'Invalid {key} probability')
            scores[key] = value

    # 관리자 상세 조회에서 사용하는 JSONB 구조 구성
    detail = {
        'step': step, 'progress': history, 'metadata': metadata,
        'boundingBox': box, 'ocr_text': text, 'ocrText': text,
        'probability': scores, 'reason': reason,
    }
    # 종합 점수, 개별 점수 및 Blob 경로를 DB에 저장
    with open_db() as db:
        cursor = db.execute('''UPDATE analysis_jobs SET status = 'COMPLETED',
            current_step = %s, completed_at = %s, edit_status = %s,
            risk_level = %s, probability = %s, reason = %s,
            ocr_status = %s, metadata_status = %s,
            cropped_blob_name = %s, heatmap_blob_name = %s,
            analysis_detail = %s, error_message = NULL
            WHERE job_id = %s AND status = 'IN_PROGRESS' ''',
            (step, now_utc(), edit_status, risk, probability, reason,
             ocr_status, metadata_status, cropped_blob_name, heatmap_blob_name,
             Jsonb(detail), job_id))
        if cursor.rowcount != 1:
            raise RuntimeError('Analysis job is no longer in progress')


# 분석 실패 상태 및 오류 메시지 DB 저장
def _fail(job_id, step, history, code, message):
    with open_db() as db:
        db.execute('''UPDATE analysis_jobs SET status = 'FAILED', current_step = %s,
            completed_at = %s, error_message = %s, analysis_detail = %s
            WHERE job_id = %s AND status = 'IN_PROGRESS' ''',
            (step, now_utc(), message, Jsonb({'step': step, 'progress': history,'error_code': code, 'message': message}), job_id))


# 외부 API 오류와 내부 서버 오류 구분
def _analysis_error(exc):
    if isinstance(exc, (Timeout, TimeoutError)):
        return 'EXTERNAL_API_TIMEOUT', '이미지 분석 요청 시간이 초과되었습니다.'
    if isinstance(exc, (ServiceRequestError, ServiceResponseError, ClientRequestError, HttpOperationError, AzureError, RequestException)):
        if (getattr(exc, 'status_code', None) in (408, 504)
                or 'timed out' in str(exc).lower() or 'timeout' in str(exc).lower()):
            return 'EXTERNAL_API_TIMEOUT', '이미지 분석 요청 시간이 초과되었습니다.'
        return 'EXTERNAL_API_ERROR', '이미지 분석 서버와의 통신 중 오류가 발생했습니다.'
    return 'INTERNAL_SERVER_ERROR', '서버 내부 오류가 발생했습니다.'


# 백그라운드 이미지 분석 실행
def _run_analysis(job_id, prepared):
    step, history = 'DETECTION', ['DETECTION']
    uploaded = []

    # SSE 진행 상태 갱신 콜백
    def progress(next_step):
        nonlocal step
        if next_step not in MESSAGES:
            raise ValueError('Unknown analysis step')
        step = next_step
        if history[-1] != step:
            history.append(step)
        _progress(job_id, step, history)

    try:
        # 분석 서비스 호출 및 결과 수신
        from services.azure_service import analyze_memo
        analysis = analyze_memo(prepared, progress=progress)
        cropped_blob_name = heatmap_blob_name = None

        # 판단 보류가 아닌 경우 크롭 이미지 및 히트맵 저장
        if analysis['result']['riskLevel'] != 'HOLD':
            cropped_bytes = analysis.get('croppedImageBytes')
            heatmap_bytes = analysis.get('heatmapImageBytes')
            if not cropped_bytes:
                raise ValueError('Missing cropped image bytes')
            cropped_blob_name = f'analyze/{job_id}/cropped.png'
            upload_original(cropped_blob_name, cropped_bytes, content_type='image/png')
            uploaded.append(cropped_blob_name)

            # Grad-CAM 히트맵이 생성된 경우에만 업로드
            if heatmap_bytes is not None:
                heatmap_blob_name = f'analyze/{job_id}/heatmap.png'
                upload_original(heatmap_blob_name, heatmap_bytes, content_type='image/png')
                uploaded.append(heatmap_blob_name)

        # 분석 결과 확정 및 DB 저장
        _complete(job_id, analysis, step, history, cropped_blob_name, heatmap_blob_name)

    # 분석 실패 처리 및 파생 이미지 정리
    except Exception as exc:
        logger.exception('Analysis failed: %s', job_id)
        code, message = _analysis_error(exc)
        try:
            _fail(job_id, step, history, code, message)
            job = _get_job(job_id)
            if job is not None and job['status'] == 'FAILED':
                for blob_name in uploaded:
                    try:
                        delete_original(blob_name)
                    except Exception:
                        logger.exception('Derived blob cleanup failed: %s', blob_name)
        except Exception:
            logger.exception('Failed to persist failure or verify cleanup: %s', job_id)


# DB 분석 결과를 사용자 API 응답 형식으로 변환
def _response(job):
    detail = job['analysis_detail'] or {}
    step = job.get('current_step') or detail.get('step') or 'DETECTION'
    status = job['status']
    # 분석 실패
    if status == 'FAILED':
        return {'success': False, 'step': step, 'status': 'FAILED',
                'message': (detail.get('message') or job.get('error_message') or '서버 내부 오류가 발생했습니다.'),
                'error_code': detail.get('error_code', 'INTERNAL_SERVER_ERROR')}
    # 분석 진행 중
    if status == 'IN_PROGRESS':
        return {'success': True, 'step': step, 'status': status, 'message': MESSAGES[step]}
    if status != 'COMPLETED':
        raise ValueError('Unexpected job status')

    # 분석 완료 또는 판단 보류 응답
    metadata = detail.get('metadata') or {}
    risk = job['risk_level']
    hold = risk == 'HOLD'
    message = ('이미지 내에서 메모 영역을 인식할 수 없어 판단을 보류합니다.' if job['reason'] == 'NO_MEMO'
               else '사진 품질이 낮아 판단을 보류합니다.') if hold else '이미지 분석 및 합성 여부 판별이 완료되었습니다.'
    
    return {'success': True, 'step': step, 'status': status, 'message': message, 'data': {
        'completedAt': iso_utc(job['completed_at']),
        'originalImageUrl': make_read_url(job['original_blob_name']),
        'metadata': {'device': metadata.get('device'), 'software': metadata.get('software'), 'capturedAt': metadata.get('capturedAt'),
                     'editStatus': normalize_edit(job['edit_status'])},
        'boundingBox': None if hold else detail.get('boundingBox'),
        'ocrText': None if hold else detail.get('ocr_text', detail.get('ocrText')),
        'ocrStatus': 'SKIPPED' if hold else job['ocr_status'],
        'result': {'riskLevel': risk, 'probability': None if hold else float(job['probability']),
                   'overlayImageUrl': make_read_url(job['heatmap_blob_name']) if not hold and job['heatmap_blob_name'] else None,
                   'reason': job['reason'] if hold else None},
    }}


# SSE 이벤트 문자열 생성
def _event(name, payload):
    return f'event: {name}\ndata: {json.dumps(payload, ensure_ascii=False, allow_nan=False)}\n\n'


# 이미지 분석 요청 접수 (POST /api/v1/images/analyze)
@router.post('/analyze', status_code=202)
async def create_analysis(background_tasks: BackgroundTasks, image: UploadFile | None = File(default=None)):
    # 업로드 파일 존재 여부 및 최대 용량 검사
    if image is None:
        return error_response(400, 'EMPTY_FILE', '이미지 파일이 필요합니다.')
    try:
        raw = await image.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            return error_response(413, 'IMAGE_SIZE_EXCEEDED', '업로드 가능한 최대 용량을 초과했습니다.')

        # 이미지 검증·전처리·메타데이터 추출
        def validate_and_encode():
            prepared = prepare_img_with_metadata(raw)
            return prepared, encode_original(prepared[0])

        prepared, upright_jpeg = await run_in_threadpool(validate_and_encode)
    except ImageInputError as exc:
        code = 'IMAGE_SIZE_EXCEEDED' if exc.status_code == 413 else exc.code
        return error_response(exc.status_code, code, str(exc))
    except Exception:
        logger.exception('Image validation failed')
        return internal_error()
    finally:
        await image.close()

    try:
        # jobId 발급 및 원본 이미지 Blob Storage 저장
        job_id = UUID(generate_job_id())
        blob_name = f'analyze/{job_id}/original.jpg'
        await run_in_threadpool(upload_original, blob_name, upright_jpeg)
        try:
            # 분석 작업 DB 등록
            await run_in_threadpool(_create_job, job_id, blob_name)
        except Exception:
            # DB 등록 여부를 확인할 수 있을 때만 원본을 정리한다.
            try:
                if await run_in_threadpool(_get_job, job_id) is None:
                    await run_in_threadpool(delete_original, blob_name)
            except Exception:
                logger.exception('Blob cleanup failed: %s', job_id)
            raise
    except Exception:
        logger.exception('Job creation failed')
        return internal_error()

    background_tasks.add_task(_run_analysis, job_id, prepared)
    return {'success': True, 'message': '이미지 분석 작업이 등록되었습니다.', 'jobId': str(job_id)}


# SSE 분석 진행 상태 및 최종 결과 전달
@router.get('/analyze/stream/{jobId}')
async def stream_analysis(jobId: str, request: Request):
    job_id = parse_job_id(jobId)
    if job_id is None:
        return not_found()
    try:
        first = await run_in_threadpool(_get_job, job_id)
    except Exception:
        logger.exception('Job lookup failed')
        return internal_error()
    if first is None:
        return not_found()

    # DB 상태 주기적으로 조회
    async def events():
        job, sent, tick, step = first, set(), 0, 'DETECTION'
        try:
            while True:
                # 클라이언트 연결 종료 확인
                if await request.is_disconnected():
                    return
                if job is None:
                    yield _event('failed', {'success': False, 'step': step, 'status': 'FAILED',
                           'error_code': 'DATA_NOT_FOUND', 'message': '해당 데이터를 찾을 수 없습니다.'})
                    return
                detail = job['analysis_detail'] or {}
                step = job.get('current_step') or detail.get('step') or step
                # 저장된 진행 이력 재전송 (재접속 지원)
                for item in detail.get('progress', [step]):
                    if item in MESSAGES and item not in sent:
                        sent.add(item)
                        yield _event('progress', {'step': item, 'status': 'IN_PROGRESS', 'message': MESSAGES[item]})
                # 완료 또는 실패 이벤트 전송 후 스트림 종료
                if job['status'] in ('COMPLETED', 'FAILED'):
                    payload = await run_in_threadpool(_response, job)
                    yield _event('completed' if job['status'] == 'COMPLETED' else 'failed', payload)
                    return
                # 연결 유지를 위한 heartbeat 및 다음 상태 조회
                tick += 1
                if tick % 30 == 0:
                    yield ': keep-alive\n\n'
                await asyncio.sleep(POLL_SECONDS)
                job = await run_in_threadpool(_get_job, job_id)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception('SSE failed: %s', job_id)
            yield _event('failed', {'success': False, 'step': step, 'status': 'FAILED',
                         'error_code': 'INTERNAL_SERVER_ERROR', 'message': '서버 내부 오류가 발생했습니다.'})

    # SSE 스트리밍 응답 반환
    return StreamingResponse(events(), media_type='text/event-stream', headers={
        'Cache-Control': 'no-cache', 'Connection': 'keep-alive', 'X-Accel-Buffering': 'no',
    })


# jobId 기준 분석 결과 재조회 (GET /api/v1/images/analyze/{jobId})
@router.get('/analyze/{jobId}')
def get_analysis(jobId: str):
    job_id = parse_job_id(jobId)
    if job_id is None:
        return not_found()
    try:
        job = _get_job(job_id)
        return not_found() if job is None else _response(job)
    except Exception:
        logger.exception('Job lookup failed')
        return internal_error()