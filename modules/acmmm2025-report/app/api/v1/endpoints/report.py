# app/api/v1/endpoints/report.py

from fastapi import APIRouter
from app.models.models import ReportRequest, ReportResponse
from app.api.v1.dependencies import ReportServiceDep
import time

router = APIRouter()

@router.post("/report")
async def get_report(
    request: ReportRequest,
    report_service: ReportServiceDep
) -> ReportResponse:
    start_time = time.time()
    report = await report_service.generate_report(request)
    end_time = time.time()
    return ReportResponse(readme_content=report, processing_time=end_time - start_time)
    