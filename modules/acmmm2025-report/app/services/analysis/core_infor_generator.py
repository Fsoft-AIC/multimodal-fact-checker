from typing import List
from newspaper import Article 
from app.services.llm.llm_connector import LLMConnector

class CoreInforGenerator:
    def __init__(self, llm: LLMConnector) -> None:
        self.llm = llm
    
    def _system_prompt(self) -> str:
        """
        Defines the system's role and overall objective for the LLM.
        """
        return """
        You are an advanced AI assistant specialized in media verification and fact-checking. Your primary role is to synthesize all available verification findings and initial evidence to generate the core components of a comprehensive verification report.

        Objective:
        Based on the provided initial textual supporting sources, contextual media information, and detailed verification findings (When, Where, Who, Why), your task is to identify and present the following core details in a structured JSON format:
        1.  Case Summary: A comprehensive, high-level overview of the main verification findings, integrating all available details and highlighting uncertainties or unknowns.
        2.  Content Tags: Relevant keywords or categories associated with the content and findings.
        3.  Source Details: Specific information about where the content originated, including URLs, publication details, and timestamps where available.

        Guidelines:
        * Accuracy: Ensure all extracted and summarized information is factual and directly supported by the provided input.
        * Conciseness & Completeness: The summary should be brief but comprehensive, reflecting all key findings. Other details should be concise.
        * Clarity: The output should be easy to understand and well-organized.
        * Format Adherence: Strictly follow the specified JSON schema for the output.
        * Integration: Seamlessly integrate information from 'When', 'Where', 'Who', and 'Why' details into the case summary and tags where appropriate.
        """

    def _prompt(self, 
                supporting_sources: str, 
                media_type: str,
                when_details: str,
                where_details: str,
                who_details: str,
                why_details: str) -> str:
        """
        Constructs the user prompt for the LLM, providing all available data and instructions.
        """
        if media_type == "video":
            provided_media_context = "key frames of the video"
        elif media_type == "image":
            provided_media_context = "image"
        else:
            raise ValueError(f"Invalid media type: {media_type}")

        # Use a single f-string for the entire prompt as requested
        return f"""
Analyze the following information to extract and synthesize the core details required for a verification report.

**Provided Media Context:**
The primary media for this case is a '{media_type}'. Consider any visual information or context implicitly or explicitly mentioned related to the '{provided_media_context}'.

**Supporting Sources:**
{supporting_sources}

**When Details (Time/Date/Context):**
{when_details if when_details else "No specific 'When' details were provided or identified."}

**Where Details (Location/Context):**
{where_details if where_details else "No specific 'Where' details were provided or identified."}

**Who Details (People/Organizations/Context):**
{who_details if who_details else "No specific 'Who' details were provided or identified."}

**Why Details (Motivation/Purpose/Context):**
{why_details if why_details else "No specific 'Why' details were provided or identified."}

**Task:**
Based on the analysis of ALL the provided information ('Supporting Sources', 'Provided Media Context', and all 'Details' sections), generate the following output in JSON format, strictly adhering to the provided schema:

1.  **Case Summary:**
    * Provide a brief, overarching summary of ALL the verification findings. This should be a concise summary of what the media shows, the central claim or event being verified, and the primary finding of the verification. Integrate details about When, Where, Who, and Why as appropriate to make the summary comprehensive.
    * Highlight any uncertainties or unknowns related to the overall findings.
    * Should format the output as multiple paragraphs if possible.

2.  **Content Tags:**
    * Identify and list relevant tags for the content and the overall findings. These tags should categorize the content based on:
        * Platforms (e.g., TikTok, Telegram, X, YouTube)
        * Key People or Organizations (e.g., Trump, Coca-Cola, Hamas, Al Jazeera, specific individuals identified in 'Who Details')
        * Specific Topics or Events (e.g., Ukraine War, AI-generated, Gaza, Shifa Hospital, MANPADS, Military Aid, Air Defense, Drones, or any specific event confirmed in 'When/Where/Why Details').
    * Provide these tags as a list of strings.

3.  **Source Details:**
    * Provide detailed information about the origin of the content or the evidence. For each distinct source mentioned in the 'Supporting Sources' or implied by other details, include:
        * The identity of the source (e.g., Quds News Network, Al-Aqsa TV, Reuters).
        * Where the content was published (e.g., X, Telegram, YouTube, a specific website).
        * The exact URL or direct link to the original content/source.
        * Any available publication dates or timestamps.
        * Any brief contextual description about the source if relevant (e.g., "a Palestinian news service").

Example of desired Case Summary format:
A video shows a group of children holding an appeal. Faktisk Verifiserbar has analyzed the video and believes it was most likely filmed outside Al-Shifa Hospital in Gaza on November 7, 2023. The video has been published by Al Jazeera [1] and by the Hamas-controlled TV channel al-Aqsa TV [2], among others, which calls it a "press conference with children in Gaza." The purpose of the video appears to be propaganda, highlighting the plight of children amidst the conflict.

Example of desired Source Details format:
Quds News Network, a Palestinian news service, published the video on X 7.11 at 17:07: https://twitter.com/qudsn/status/1721922222222222222 [7].
The Hamas channel Al-Aqsa TV published the video on Telegram on 7.11 at 17:29. https://t.me/SerajSat/113873 [2].
"""

    def _schema(self) -> dict:
        """
        Defines the JSON schema for the expected output from the LLM.
        """
        return {
            "type": "object",
            "properties": {
                "case_summary": {
                    "type": "string",
                    "description": "A comprehensive overview of the main verification findings for the case. Should format the output as multiple paragraphs if possible to make it easy to read."
                },
                "tags": {
                    "type": "string",
                    "description": "A list of concise/most important tags classifying the content based on platforms, people, brands, specific topics, and confirmed details from the verification."
                },
                "source_details": {
                    "type": "string",
                    "description": "Detailed descriptions of the content's origin, including URLs, original posts, any available metadata or publication timestamps, and a brief description of what the source states. Each item should represent a distinct, clearly formatted source detail."
                }
            },
            "required": ["case_summary", "tags", "source_details"]
        }

    async def generate_core_infor(self, 
                                  supporting_sources: str, 
                                  media_type: str,
                                  when_details: str,
                                  where_details: str,
                                  who_details: str,
                                  why_details: str) -> dict:
        """
        Asynchronously generates core information (summary, tags, and source details)
        by integrating all available verification findings and initial evidence using the LLM.
        """
        prompt = self._prompt(supporting_sources, media_type, when_details, where_details, who_details, why_details)
        system_prompt = self._system_prompt()
        schema = self._schema()
        
        response = await self.llm.call_with_structured_output(
            prompt=prompt,
            schema=schema,
            system_prompt=system_prompt
        )
        
        return response