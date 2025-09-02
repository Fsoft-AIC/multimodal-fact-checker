from typing import List, Dict, Any
import logging
from app.models.models import ReportRequest
from app.services.analysis.output_processor import ReadmeProcessor
from app.services.supporting_sources.supporting_sources import SupportingSource
logger = logging.getLogger(__name__)

class ReadmeGeneratorService:
    """Service to generate comprehensive README files from analysis data"""
    
    def __init__(self):
        self.output_processor = ReadmeProcessor()
    
    async def generate_readme(self, 
                              request: ReportRequest, 
                              case_summary: str, 
                              tags: List[str], 
                              source_details: List[str], 
                              where: str, 
                              when: str, 
                              who: str, 
                              why: str, 
                              supporting_sources: List[SupportingSource],
                              media: List[str], # image or frames
                              video_result: str,
                              ) -> str:
        """Generate a comprehensive README markdown file"""
        
        links = ""
        for i, source in enumerate(supporting_sources):
            links += f"\t[{i}] {source.source}\n"
        
        report = f"""# Case Summary
{case_summary}
- Verified: Verified.
- Geolocation: {request.location_analysis.latitude}, {request.location_analysis.longitude}
- Date: {request.timestamp}

# Content Classification
- **Tags:** {tags}

# Verified Evidence
- **Source Details:** 
{source_details}

- **Where? (Location):**

{self.output_processor.process_readme(where, media)}

- **When? (Time):**

{self.output_processor.process_readme(when, media)}

- **Who? (Entities Involved):**

{self.output_processor.process_readme(who, media)}

- **Why? (Motivation or Intent):**

{self.output_processor.process_readme(why, media)}

# Forensic Analysis
- **Authenticity Assessment:** {"AI Generated" if request.media_analysis.ai_generated else "Not AI Generated"}
- **Verification Tools & Methods:** 
- **Synthetic Type (if applicable):**
- **Other Artifacts:**

# Other Evidence & Findings
- **Supporting Sources:**

    Links: 
{links}
- **Cross-Checking Information:** 
- **Other Info:**
    {f"\nVideo transcript: {video_result}" if video_result else ""}
"""

        return report