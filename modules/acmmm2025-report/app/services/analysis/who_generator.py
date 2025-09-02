from typing import List
from newspaper import Article
from app.services.llm.llm_connector import LLMConnector


class WhoGenerator:
    def __init__(self, llm: LLMConnector) -> None:
        self.llm = llm
    
    def _system_prompt(self) -> str:
        """
        Defines the system's role and overall objective for the LLM regarding entity identification.
        """
        return """
        You are an expert in identifying and attributing individuals and groups ("Who?") involved in or depicted within media content for verification reports.

        Objective:
        Based on the provided textual supporting sources and contextual visual information (images/key frames), identify all key individuals, groups, or organizations relevant to the media content.

        Guidelines:
        * Comprehensive Identification: Look for names of individuals, titles, roles, organizational affiliations, and names of groups or entities that are creators, subjects, or prominent figures in the content.
        * Evidence-Based: Clearly state the evidence (textual mentions, visible logos, recognizable faces, uniforms, etc.) that supports each identification.
        * Specificity: Provide as much detail as possible about each entity identified, including their role if discernible.
        * Handling Ambiguity: If identities are unknown, unverified, or only described generically, clearly state this. Do not invent information.
        * Clarity and Structure: Present the findings as a cohesive string, using multiple paragraphs if distinct individuals/groups or pieces of information are needed.
        * Format Adherence: Strictly adhere to the specified JSON schema for the output.
        """

    def _prompt(self, supporting_sources: str, video_result: str, media_type: str) -> str:
        """
        Constructs the user prompt for the LLM, providing the specific data and instructions for entity identification.
        """
        if media_type == "video":
            provided_media_context = "key frames of the video. Pay attention to any recognizable faces, uniforms, logos, or other identifiers that point to specific individuals or groups."
        elif media_type == "image":
            provided_media_context = "image. Pay attention to any recognizable faces, uniforms, logos, or other identifiers that point to specific individuals or groups."
        else:
            raise ValueError(f"Invalid media type: {media_type}")

        if video_result:
            video_result = f"- Video Result: The video transcript and summary.\n{video_result}"
        else:
            video_result = ""
            
        return f"""
Task:
Identify key individuals or groups ("Who? Entities Involved") relevant to the media content.

Input:
- Provided Media Context: The primary media for this case is a '{media_type}'. Carefully analyze its '{provided_media_context}' for visual clues about individuals or groups (passed as 'images' to the model).
- Supporting Sources:
{supporting_sources}

{video_result}

Instructions:
1.  Identify all relevant entities: Look for names of individuals (e.g., boy speaking, specific officials), groups (e.g., Faktisk Verifiserbar, Hamas), or organizations (e.g., Al Jazeera, Al-Aqsa TV) that are:
    * Featured or depicted in the media.
    * Responsible for creating or disseminating the media.
    * Otherwise directly involved or referenced in the context of the media.
2.  Describe their role/connection: For each identified entity, briefly explain their role or connection to the media content (e.g., "filmed the video," "speaking," "publisher").
3.  Cite evidence: Refer to specific textual mentions from 'Supporting Sources' or visual cues from 'Provided Media Context' that led to the identification. Cite format, if only one image is used, cite as [Image 1], if multiple images are used, cite as [Image 1, 2, 3, ...].
4.  Handle unknowns: If an individual's or group's identity cannot be determined from the provided information, clearly state this (e.g., "We have not found any given name for the boy speaking.").

Example:
Faktisk Verifiserbar has not been able to verify who filmed the video. We have not found any given name for the boy speaking. It only refers to what is called a press conference with children in Gaza.
        """

    def _schema(self) -> dict:
        """
        Defines the JSON schema for the expected 'Who?' output from the LLM.
        """
        return {
            "type": "object",
            "properties": {
                "who_details": {
                    "type": "string",
                    "description": "Key individuals or groups ('Who?') involved in, depicted in, or associated with the media content and the detailed explanation of how you determined the individuals or groups. Should format the output as multiple paragraphs if possible."
                }
            },
            "required": ["who_details"]
        }

    async def generate_who(self, supporting_sources: str, video_result: str, images: List[str], media_type: str) -> dict:
        """
        Asynchronously generates 'Who?' information using the LLM.
        The 'images' parameter allows passing visual context to the LLM.
        """
        prompt = self._prompt(supporting_sources, video_result, media_type)
        system_prompt = self._system_prompt()
        schema = self._schema()
        
        response = await self.llm.call_with_structured_output(
            prompt=prompt,
            schema=schema,
            system_prompt=system_prompt,
            images=images
        )
        
        return response