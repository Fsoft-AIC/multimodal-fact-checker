from fastapi import Depends
from typing import Annotated
from app.services.analysis.report_service import ReportService
from app.services.supporting_sources.supporting_sources import SupportingSourcesService
from app.configs.settings import settings, Settings

async def get_settings():
    return settings
SettingsDep = Annotated[Settings, Depends(get_settings)]

async def get_report_service(settings: SettingsDep):
    service = ReportService(settings)
    try:
        yield service
    finally:
        pass

ReportServiceDep = Annotated[ReportService, Depends(get_report_service)]