from pydantic_settings import BaseSettings
import os

class Settings(BaseSettings):
    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    
    # Database
    query_dataset_folder: str = os.getenv("QUERY_DATASET_FOLDER", "query_dataset")
    
    # LLM Providers
    llm_provider: str = os.getenv("LLM_PROVIDER", "gemini")
    llm_model: str = os.getenv("LLM_MODEL", "gemini-2.0-flash")
    llm_api_key: str = os.getenv("LLM_API_KEY")
    
    # Local Development
    cors_origins: list = ["http://localhost:3000", "http://127.0.0.1:3000"]
    
    # File handling
    max_images: int = 50
    allowed_image_extensions: list = [".jpg", ".jpeg", ".png", ".webp"]
    
    google_application_credentials: str = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "google_application_credentials.json")
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = google_application_credentials
    
    # Video Cache
    video_cache_file: str = os.getenv("VIDEO_CACHE_FILE", "video_cache.json")
    
    class Config:
        env_file = ".env"
        case_sensitive = False

settings = Settings()