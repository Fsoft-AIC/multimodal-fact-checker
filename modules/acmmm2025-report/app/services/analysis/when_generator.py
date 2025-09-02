from typing import List
from newspaper import Article
from app.services.llm.llm_connector import LLMConnector


class WhenGenerator:
    def __init__(self, llm: LLMConnector) -> None:
        self.llm = llm
    
    def _system_prompt(self) -> str:
        """
        Defines the system's role and overall objective for the LLM regarding temporal verification.
        """
        return """
        You are an expert in chronolocation and timeline reconstruction for media verification. Your primary task is to accurately establish the timeframe ("When?") of the provided media content.

        Objective:
        Based on the provided textual supporting sources and contextual visual information (images/key frames), extract and synthesize all temporal indicators to determine the accurate date and time of the media's creation or significant circulation.

        Guidelines:
        * Comprehensive Analysis: Examine all clues including explicit dates, timestamps, metadata, mentions of events, publication histories, and visual cues like lighting, shadows, or seasonal elements.
        * Reasoned Explanation: Provide a clear, detailed explanation of how the timeframe was established, citing specific evidence.
        * Consistency: Address any potential discrepancies or conflicting temporal information found in the sources.
        * Clarity and Structure: Present the findings as a cohesive string, using multiple paragraphs for readability if distinct pieces of evidence or reasoning are needed.
        * Format Adherence: Strictly adhere to the specified JSON schema for the output.
        """

    def _prompt(self, supporting_sources: str, video_result: str, media_type: str) -> str:
        """
        Constructs the user prompt for the LLM, providing the specific data and instructions for temporal analysis.
        """
        if media_type == "video":
            provided_media_context = "key frames of the video. Analyze visual elements such as lighting, shadows, and any visible clocks or dates."
        elif media_type == "image":
            provided_media_context = "image. Analyze visual elements such as lighting, shadows, and any visible clocks or dates."
        else:
            raise ValueError(f"Invalid media type: {media_type}")
            
        if video_result:
            video_result = f"- Video Result: The video transcript and summary.\n{video_result}"
        else:
            video_result = ""
            
        return f"""
Task:
Establish the accurate timeframe ("When?") for the media content.

Input:
- Provided Media Context: The primary media for this case is a '{media_type}'. Consider its '{provided_media_context}' for any visual temporal indicators (passed as 'images' to the model).
- Supporting Sources:
{supporting_sources}

{video_result}

Instructions:
1.  Identify all temporal indicators: Look for explicit dates of publication, creation dates from file metadata, timestamps from social media posts, mentions of specific events with known dates, references to past or future events in the media content itself, and any contextual information (e.g., weather descriptions, daylight/nighttime, seasonal references).
2.  Analyze visual evidence: Examine the images for any visual temporal indicators, such as lighting, shadows, or any visible clocks or dates. Detect the text in the images so that you can use it to determine the date and time. When you analyze the images, you need to cite which image you used to determine the date and time. Cite format, if only one image is used, cite as [Image 1], if multiple images are used, cite as [Image 1, 2, 3, ...].
3.  Synthesize findings: Combine all identified clues to establish the most probable date and time. If there are multiple sources, prioritize official metadata or verified publication timestamps.
4.  Explain the reasoning: Clearly articulate how you determined the timeframe. Mention specific pieces of evidence that support your conclusion. If you analyze shadows or other visual cues, explain your methodology (e.g., using sun-tracking tools).

Example:
There are several indicators that the video is from November 7. We have done several image searches on screenshots from the video, and the earliest hits we get are from November 7. Al Jazeera [1] has published the video on YouTube and writes there that it is from November 7. We have not received any hits earlier than November 7. As of November 7, the video has been shared, published and spread on social media and a number of websites.

Visual analysis of the key frames, particularly [Image 1, 2, 3] shows that .... One image [Image 2] shows text...".

The weather is consistent with it being sunny on 7.11. We recognize details in the video from photos taken on 7.11. We also see many tents in the video that are not usually in front of the hospital, but have been set up in connection with many people seeking refuge outside the hospital during the ongoing war in Gaza.

Metadata from the video published on Al-Aqsa TV on Telegram on November 7, 17.29, shows a filename with a date and time: 2023-11-09 13.27.24.mp4 (filename), while the creation date of the file is 2023:11:07 16:10:09 (which is 17.10 in Central European Time/Oslo, GMT + 1).

The boy speaking in the video says at the beginning of the appeal "after 7th of October", and it is therefore highly unlikely that the video was filmed before this.

        """

    def _schema(self) -> dict:
        """
        Defines the JSON schema for the expected 'When?' output from the LLM.
        """
        return {
            "type": "object",
            "properties": {
                "when_details": {
                    "type": "string",
                    "description": "Accurate timeframe ('When?' Date, Time, and Timezone) for the media content and the detailed explanation of how you determined the timeframe. Should format the output as multiple paragraphs if possible. In final output, write a short claim about the accurate timeframe that the media was created or published earliest. (Mean the orignal date and time of the media)"
                }
            },
            "required": ["when_details"]
        }

    async def generate_when(self, supporting_sources: str, video_result: str, images: List[str], media_type: str) -> dict:
        """
        Asynchronously generates 'When?' information using the LLM.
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
