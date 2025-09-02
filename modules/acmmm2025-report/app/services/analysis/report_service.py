import asyncio
from typing import List
from newspaper import Article
from app.configs.settings import settings, Settings
from app.services.analysis.core_infor_generator import CoreInforGenerator
from app.services.analysis.readme_generator import ReadmeGeneratorService
from app.services.analysis.when_generator import WhenGenerator
from app.services.analysis.where_generator import WhereGenerator
from app.services.analysis.who_generator import WhoGenerator
from app.services.analysis.why_generator import WhyGenerator
from app.services.llm.llm_connector import LLMFactory
from app.models.models import ReportRequest
from app.services.supporting_sources.supporting_sources import SupportingSourcesService, SupportingSource
from app.services.video_processor.video_summarizer import VideoSummarizer

class ReportService:
    def __init__(self, settings: Settings = settings) -> None:
        llm_factory = LLMFactory()
        llm = llm_factory.get_llm_connector(settings.llm_provider, settings.llm_model, settings.llm_api_key)

        self.llm = llm
        self.readme_generator = ReadmeGeneratorService()
        self.supporting_sources_service = SupportingSourcesService(settings)
        self.core_infor_generator = CoreInforGenerator(llm)
        self.when_generator = WhenGenerator(llm)
        self.where_generator = WhereGenerator(llm)
        self.who_generator = WhoGenerator(llm)
        self.why_generator = WhyGenerator(llm)
        self.video_summarizer = VideoSummarizer(settings=settings)
        
    async def _supporting_sources_to_string(self, supporting_sources: List[SupportingSource]) -> str:
        if not supporting_sources or len(supporting_sources) == 0:
            return "No supporting sources found"
        
        text = ""
        for num, supporting_source in enumerate(supporting_sources):
            text += f"""
            [{num}] 
            Title: {supporting_source.title}
            Content: {supporting_source.content}
            Author: {supporting_source.author}
            Source: {supporting_source.source}
            Date: {supporting_source.date} \n\n
            """
        return text
    
    async def generate_report(self, request: ReportRequest) -> str:
        # 1. Get the supporting sources for the report
        supporting_sources = await self.supporting_sources_service.get_supporting_sources(request.media, request.media_id, request.media_url)
        
        supporting_sources_string = await self._supporting_sources_to_string(supporting_sources)
        
        # # 2. Generate the video transcript and summary
        # if request.media_type == "video" and request.media_file_obj_id:
        #     video_result = self.video_summarizer.generate_content_from_file_obj_id(request.media_file_obj_id)
        # else:
        #     video_result = None
        
        # 2. Get the video transcript and summary
        if request.media_type == "video" and request.media_transcript:
            video_result = request.media_transcript
        else:
            video_result = None
        
        tasks = [
            self.where_generator.generate_where(supporting_sources_string, video_result, request.media, request.media_type), # Where
            self.when_generator.generate_when(supporting_sources_string, video_result, request.media, request.media_type), # When
            self.who_generator.generate_who(supporting_sources_string, video_result, request.media, request.media_type), # Who
            self.why_generator.generate_why(supporting_sources_string, video_result, request.media, request.media_type)
        ]
        
        results = await asyncio.gather(*tasks)
        
        where = results[0].get("where_details")
        when = results[1].get("when_details")
        who = results[2].get("who_details")
        why = results[3].get("why_details")
        
        core_infor = await self.core_infor_generator.generate_core_infor(supporting_sources_string, request.media_type, where, when, who, why)
        
        case_summary = core_infor.get("case_summary")
        tags = core_infor.get("tags")
        source_details = core_infor.get("source_details")
        
        # Generate the Readme
        readme = await self.readme_generator.generate_readme(
            request=request,
            case_summary=case_summary,
            tags=tags,
            source_details=source_details,
            where=where,
            when=when,
            who=who, 
            why=why, 
            supporting_sources=supporting_sources, 
            media=request.media,
            video_result=video_result
            )
        
        return readme
    
    
    