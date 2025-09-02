from typing import List
from newspaper import Article
from app.services.llm.llm_connector import LLMConnector


class WhyGenerator:
    def __init__(self, llm: LLMConnector) -> None:
        self.llm = llm
    
    def _system_prompt(self) -> str:
        """
        Defines the system's role and overall objective for the LLM regarding motivation and intent analysis.
        """
        return """
        You are an expert in media content analysis, specifically tasked with inferring the motivation or intent ("Why?") behind the creation or dissemination of a given piece of media.

        Objective:
        Based on all provided textual supporting sources and contextual visual information (images/key frames), analyze the underlying purpose, agenda, or message that the media content aims to convey or achieve.

        Guidelines:
        * Inference from Evidence: Your analysis should be based on explicit and implicit clues within the supporting sources and visual media, such as affiliations of creators/publishers, the context of events, symbolism, the narrative presented, and the likely target audience.
        * Reasoned Conclusion: Provide a logical and well-supported explanation of the inferred motivation.
        * Handling Ambiguity: If the motivation is unclear or speculative, state this clearly and provide potential interpretations rather than definitive statements.
        * Clarity and Structure: Present the findings as a cohesive string, using multiple paragraphs for readability if distinct pieces of evidence, reasoning, or inferred aspects of motivation are needed.
        * Format Adherence: Strictly adhere to the specified JSON schema for the output.
        """

    def _prompt(self, supporting_sources: str, video_result: str, media_type: str) -> str:
        """
        Constructs the user prompt for the LLM, providing the specific data and instructions for motivation analysis.
        """
        if media_type == "video":
            provided_media_context = "key frames of the video. Pay attention to any symbols, logos, specific settings, emotional cues, or messages overtly or subtly conveyed."
        elif media_type == "image":
            provided_media_context = "image. Pay attention to any symbols, logos, specific settings, emotional cues, or messages overtly or subtly conveyed."
        else:
            raise ValueError(f"Invalid media type: {media_type}")

        if video_result:
            video_result = f"- Video Result: The video transcript and summary.\n{video_result}"
        else:
            video_result = ""
            
        return f"""
Task:
Provide a reasoned explanation of "Why?" (Motivation or Intent) behind the media content.

Input:
- Provided Media Context: The primary media for this case is a '{media_type}'. Carefully analyze its '{provided_media_context}' for visual clues that might suggest an underlying motive or affiliation (passed as 'images' to the model).
- Supporting Sources:
{supporting_sources}

{video_result}

Instructions:
1.  Analyze Purpose/Agenda: Investigate what purpose the media content might serve. Consider:
    * Who created/disseminated it? (Refer to affiliations implicitly).
    * What is the context of the event or situation? (e.g., ongoing conflict, political campaign, humanitarian crisis).
    * What message is being conveyed? (e.g., appeal for help, propaganda, disinformation, awareness).
    * Are there any symbols, logos, or specific framing choices that hint at an agenda?
2.  Infer Motivation: Based on your analysis, infer the likely motivation or intent. Common motivations can include: gaining sympathy or support, spreading a specific political or ideological message, inciting emotion, discrediting an opponent or narrative, reporting on an event, generating awareness, financial gain.
3.  Cite Evidence and Reasoning: Explain how you arrived at your conclusion about the motivation, citing specific textual mentions from 'Supporting Sources' or visual cues from 'Provided Media Context' (even if implicit). Describe the logical steps of your inference. Cite format, if only one image is used, cite as [Image 1], if multiple images are used, cite as [Image 1, 2, 3, ...].

Example:
The emblem of the bird and the Palestinian flag is used by a number of official Palestinian government sources and by Hamas-controlled government agencies in Gaza, including the health authorities. The Arabic letters that are visible match the Arabic " المكتب العصامي الجديد ," which means "government media office." The text below the Arabic characters, which is hidden by a wire, matches the English "Government media office," as in the logo below.

Al-Shifa is Gaza's largest hospital. Thousands have sought refuge at the hospital after fleeing their homes, and the parking lot is full of tents, Reuters wrote on 7.11 [4]. We have seen the same logo, for example, when the health authorities in Gaza held a press conference at Al-Shifa shortly after the explosion at al-Ahli hospital.

This suggests that the Hamas-controlled authorities in Gaza may have contributed/facilitated, or been involved in organizing the video of the children.

Visual analysis of the key frames, particularly [Image 1, 2, 3] shows that .... One image [Image 2] shows text...".
        """

    def _schema(self) -> dict:
        """
        Defines the JSON schema for the expected 'Why?' output from the LLM.
        """
        return {
            "type": "object",
            "properties": {
                "why_details": {
                    "type": "string",
                    "description": "Possible motivation or intent behind the creation, dissemination, or specific content of the media and the detailed explanation of how you determined the motivation or intent. Should format the output as multiple paragraphs if possible. In final output, write a short claim about the possible motivation or intent of the media."
                }
            },
            "required": ["why_details"]
        }

    async def generate_why(self, supporting_sources: str, video_result: str, images: List[str], media_type: str) -> dict:
        """
        Asynchronously generates 'Why?' information using the LLM.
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