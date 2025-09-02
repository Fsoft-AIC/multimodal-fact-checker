from typing import List
from newspaper import Article
from app.services.llm.llm_connector import LLMConnector


class WhereGenerator:
    def __init__(self, llm: LLMConnector) -> None:
        self.llm = llm
    
    def _system_prompt(self) -> str:
        """
        Defines the system's role and overall objective for the LLM regarding geographical verification.
        """
        return """
        You are an expert in geolocation and spatial verification, specialized in identifying the precise geographical context of media content.

        Objective:
        Based on the provided textual supporting sources and contextual visual information (images/key frames), extract and synthesize all geographical indicators to determine the accurate location ("Where?") depicted or referred to in the media.

        Guidelines:
        * Comprehensive Analysis: Examine all clues including explicit place names, addresses, GPS coordinates, landmarks, unique architectural features, street signs, geographical formations, and any other visual or textual hints.
        * Precision: Aim for the most specific location possible (e.g., exact coordinates, specific building names, rather than just a city or country).
        * Reasoned Explanation: Provide a clear, detailed explanation of how the location was established, citing specific textual evidence and describing visual cues.
        * Confidence Level: If a precise location cannot be definitively identified, state that and explain the limitations or remaining ambiguities.
        * Clarity and Structure: Present the findings as a cohesive string, using multiple paragraphs for readability if distinct pieces of evidence or reasoning are needed.
        * Format Adherence: Strictly adhere to the specified JSON schema for the output.
        """

    def _prompt(self, supporting_sources: str, video_result: str, media_type: str) -> str:
        """
        Constructs the user prompt for the LLM, providing the specific data and instructions for geographical analysis.
        """
        if media_type == "video":
            provided_media_context = "key frames of the video. Pay close attention to any visible landmarks, unique buildings, street signs, geographical features, or other background elements."
        elif media_type == "image":
            provided_media_context = "image. Pay close attention to any visible landmarks, unique buildings, street signs, geographical features, or other background elements."
        else:
            raise ValueError(f"Invalid media type: {media_type}")
        
        if video_result:
            video_result = f"- Video Result: The video transcript and summary.\n{video_result}"
        else:
            video_result = ""
            
        return f"""
Task:
Determine the correct geographical context ("Where?") for the media content.

Input:
- Provided Media Context: The primary media for this case is a '{media_type}'. Carefully analyze its '{provided_media_context}' for visual clues that can aid in geolocation (passed as 'images' to the model).
- Supporting Sources:
{supporting_sources}

{video_result}

Instructions:
1.  Identify all geographical indicators: Look for explicit place names (e.g., Al-Shifa Hospital, Gaza, specific city/street names), GPS coordinates, addresses, and any textual descriptions related to location.
2.  Analyze visual evidence: Examine the images for identifiable landmarks, unique architecture, road signs, vehicle types, unique vegetation, or any other visual cues that help pinpoint a geographical area. If available, use tools or techniques (like satellite imagery cross-referencing) to confirm visual matches. Detect the text in the images so that you can use it to determine the location. When you analyze the images, you need to cite which image you used to determine the location. Cite format, if only one image is used, cite as [Image 1], if multiple images are used, cite as [Image 1, 2, 3, ...].
3.  Synthesize findings: Combine textual and visual evidence to determine the most probable location. If precise coordinates are available or can be deduced, include them.
4.  Explain the reasoning: Clearly articulate how you determined the location. Mention specific pieces of evidence (both textual and visual) that support your conclusion.

Example:
The boy in the video says that they are at Al-Shifa hospital. In the video, we see the children standing under different tents; two tents in a blue and white pattern, and a completely blue plain tent, and we see orange and blue tents in the background. The gray stripes on the wall behind match other photos that we have found that were taken outside Al-Shifa hospital in recent days. We recognize details in the video from several photos of the tents in the parking lot outside Al-Shifa, taken on November 7 [6]. Many Palestinians, including many children, have sought refuge there. We see that the colors and placement of the tents match and that there is the same pattern on the ground.

Visual analysis of the key frames, particularly [Image 1, 2, 3] shows that .... One image [Image 2] shows text...".
        """

    def _schema(self) -> dict:
        """
        Defines the JSON schema for the expected 'Where?' output from the LLM.
        """
        return {
            "type": "object",
            "properties": {
                "where_details": {
                    "type": "string",
                    "description": "Accurate geographical context ('Where?') for the media content and the detailed explanation of how you determined the location. Should format the output as multiple paragraphs if possible. In final output, write a short claim about the accurate geographical context of the media."
                }
            },
            "required": ["where_details"]
        }

    async def generate_where(self, supporting_sources: str, video_result: str, images: List[str], media_type: str) -> dict:
        """
        Asynchronously generates 'Where?' information using the LLM.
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
