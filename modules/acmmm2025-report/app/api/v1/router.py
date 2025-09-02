from fastapi import APIRouter
from app.api.v1.endpoints.report import router as report_router

router = APIRouter()
router.include_router(report_router, tags=["Report"])