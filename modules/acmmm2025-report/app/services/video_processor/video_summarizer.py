import json
import os
import time
from typing import Optional, Dict, Any
from google import genai
from app.configs.settings import settings, Settings

class VideoSummarizer:
    def __init__(self, settings: Settings = settings):
        """
        Initialize the VideoSummarizer with API key and cache file.
        
        Args:
            settings: Settings object
        """
        self.settings = settings
        self.client = genai.Client(api_key=settings.llm_api_key)
        self.cache_file = settings.video_cache_file
        self.cache = self._load_cache()
    
    def _load_cache(self) -> Dict[str, Dict[str, Any]]:
        """Load the cache from JSON file."""
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, 'r') as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                print(f"Warning: Could not load cache file {self.cache_file}. Starting with empty cache.")
                return {}
        return {}
    
    def _save_cache(self):
        """Save the cache to JSON file."""
        try:
            with open(self.cache_file, 'w') as f:
                json.dump(self.cache, f, indent=2)
        except IOError as e:
            print(f"Warning: Could not save cache file {self.cache_file}: {e}")
    
    def _wait_for_processing(self, file_obj, max_wait_time: int = 300) -> bool:
        """
        Wait for file to finish processing.
        
        Args:
            file_obj: The uploaded file object
            max_wait_time: Maximum time to wait in seconds
            
        Returns:
            True if file becomes ACTIVE, False if timeout or error
        """
        start_time = time.time()
        
        while file_obj.state == "PROCESSING":
            if time.time() - start_time > max_wait_time:
                print(f"Timeout: File {file_obj.name} did not become active within {max_wait_time} seconds")
                return False
            
            print(f"File {file_obj.name} is still processing, waiting...")
            time.sleep(3)
            
            try:
                file_obj = self.client.files.get(name=file_obj.name)
            except Exception as e:
                print(f"Error checking file status: {e}")
                return False
        
        return file_obj.state == "ACTIVE"
    
    def upload_video(self, media_id: str, file_path: str, force_reupload: bool = False) -> Optional[Any]:
        """
        Upload a video file or retrieve from cache.
        
        Args:
            media_id: Unique identifier for the media file
            file_path: Path to the video file
            force_reupload: If True, ignore cache and upload again
            
        Returns:
            The uploaded file object if successful, None otherwise
        """
        # Check if file exists
        if not os.path.exists(file_path):
            print(f"Error: File {file_path} does not exist")
            return None
        
        # Check cache first (unless force_reupload is True)
        if not force_reupload and media_id in self.cache:
            cached_info = self.cache[media_id]
            print(f"Found cached file for media_id: {media_id}")
            
            # Try to get the file from the API to verify it still exists
            try:
                file_obj = self.client.files.get(name=cached_info['file_name'])
                if file_obj.state == "ACTIVE":
                    print(f"Using cached file: {cached_info['file_name']}")
                    return file_obj
                else:
                    print(f"Cached file {cached_info['file_name']} is not active, re-uploading...")
            except Exception as e:
                print(f"Cached file {cached_info['file_name']} no longer exists, re-uploading...")
                # Remove from cache if file no longer exists
                del self.cache[media_id]
                self._save_cache()
        
        # Upload the file
        try:
            print(f"Uploading file: {file_path}")
            uploaded_file = self.client.files.upload(file=file_path)
            print(f"File uploaded. File ID: {uploaded_file.name}")
            
            # Wait for processing
            if self._wait_for_processing(uploaded_file):
                print(f"File {uploaded_file.name} is now ACTIVE")
                
                # Cache the file info
                self.cache[media_id] = {
                    'file_name': uploaded_file.name,
                    'file_path': file_path,
                    'upload_time': time.time(),
                    'state': uploaded_file.state
                }
                self._save_cache()
                
                return uploaded_file
            else:
                print(f"File {uploaded_file.name} failed to become active")
                return None
                
        except Exception as e:
            print(f"Error uploading file: {e}")
            return None
    
    def get_file(self, media_id: str) -> Optional[Any]:
        """
        Get a file object by media_id from cache.
        
        Args:
            media_id: The media identifier
            
        Returns:
            The file object if found and active, None otherwise
        """
        if media_id not in self.cache:
            print(f"No cached file found for media_id: {media_id}")
            return None
        
        cached_info = self.cache[media_id]
        try:
            file_obj = self.client.files.get(name=cached_info['file_name'])
            if file_obj.state == "ACTIVE":
                return file_obj
            else:
                print(f"Cached file {cached_info['file_name']} is not active")
                return None
        except Exception as e:
            print(f"Error retrieving cached file: {e}")
            return None
    
    def generate_content(self, file_obj: Any) -> Optional[str]:
        """
        Generate content using the uploaded file.
        
        Args:
            file_obj: The uploaded file object
            prompt: The prompt for content generation
            model: The model to use for generation
            
        Returns:
            Generated content as string, or None if error
        """
        try:
            print(file_obj)
            response = self.client.models.generate_content(
                model=self.settings.llm_model,
                contents=[file_obj, self._prompt()]
            )
            return response.text
        except Exception as e:
            print(f"Error generating content: {e}")
            return None
    
    def list_cached_files(self) -> Dict[str, Dict[str, Any]]:
        """Return the current cache."""
        return self.cache.copy()
    
    def clear_cache(self):
        """Clear the cache."""
        self.cache.clear()
        self._save_cache()
        print("Cache cleared")

    def _prompt(self) -> str:
        prompt = """
        TASK: Generate a complete video transcript and summary
        The transcript should be the sound of the video, what people are saying, not describing the video.
        
        OUTPUT FORMAT:
        {
            "transcript": "The transcript of the video in English. ",
            "summary": "A summary of the video content."
        }

        Please follow the guidelines and format the output according to the schema.
        """
        
        return prompt


    def generate_content_from_file_obj_id(self, file_obj_id: str) -> Optional[str]:
        """
        Generate content from a file object ID.
        """
        print(f"Generating content from file object ID: {file_obj_id}")
        try:
            file_obj = self.client.files.get(name=file_obj_id)
            if file_obj and file_obj.state == "ACTIVE":
                return self.generate_content(file_obj)
            else:
                print(f"File {file_obj_id} is not active or not found")
                return None 
        except Exception as e:
            print(f"Error generating content from file object ID: {e}")
            return None
    
# Example usage
if __name__ == "__main__":
    # Initialize uploader
    uploader = VideoSummarizer()
    
    # media_id = "ID212"
    # file_path = "C:/Users/phanh/Downloads/ID212/ID212/input/media/8f8b20eb-b23a-4e7e-aedf-4b05e9233b92.mp4"
    
    # file_obj = uploader.upload_video(media_id, file_path)
    
    # if file_obj:
    #     result = uploader.generate_content(file_obj)
    #     print(result)
    
    result = uploader.generate_content_from_file_obj_id("files/27kd0fmap4ye")
    print(result)