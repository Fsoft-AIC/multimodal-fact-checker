# app/services/supporting_sources/supporting_sources.py

import asyncio
import os
from typing import List, Optional, Tuple
from app.configs.settings import Settings, settings
from google.cloud import vision
from newspaper import Article
from playwright.sync_api import sync_playwright
import json
from urllib.parse import urlparse

class SupportingSource:
    def __init__(self, title: str = None, content: str = None, author: str = None, source: str = None, date: str = None):
        self.title = title
        self.content = content
        self.author = author
        self.source = source
        self.date = date
        
    def to_dict(self):
        """Convert SupportingSource to dictionary for JSON serialization"""
        return {
            'title': self.title,
            'content': self.content,
            'author': self.author if isinstance(self.author, str) else (self.author if self.author is None else str(self.author)),
            'source': self.source,
            'date': self.date.isoformat() if hasattr(self.date, 'isoformat') else str(self.date) if self.date else None
        }
    
    @classmethod
    def from_dict(cls, data: dict):
        """Create SupportingSource from dictionary"""
        return cls(
            title=data.get('title'),
            content=data.get('content'),
            author=data.get('author'),
            source=data.get('source'),
            date=data.get('date')
        )
        
    def __repr__(self):
        return f"SupportingSource(title='{self.title}', source='{self.source}', author='{self.author}')"
    
class SupportingSourcesService:
    
    def __init__(self, settings: Settings = settings) -> None:
        self.settings = settings
    
    def _save_links(self, full_matching_links: List[str], partial_matching_links: List[str], media_id: str):
        """Save links to file"""
        try:
            os.makedirs(os.path.join(self.settings.query_dataset_folder, f"media_{media_id}"), exist_ok=True)
            
            file_path = os.path.join(self.settings.query_dataset_folder, f"media_{media_id}", f"links.json")
            with open(file_path, "w", encoding='utf-8') as f:
                json.dump({"full_matching_links": full_matching_links, "partial_matching_links": partial_matching_links}, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"Error saving links: {e}")
    
    def _load_links(self, media_id: str) -> Tuple[List[str], List[str]]:
        """Load links from file"""
        try:
            file_path = os.path.join(self.settings.query_dataset_folder, f"media_{media_id}", f"links.json")
            with open(file_path, "r", encoding='utf-8') as f:
                return json.load(f).get("full_matching_links"), json.load(f).get("partial_matching_links")
        except Exception as e:
            return [], []
    
    def _save_supporting_sources(self, supporting_sources: List[SupportingSource], media_id: str):
        """Save supporting sources to file"""
        try:
            os.makedirs(os.path.join(self.settings.query_dataset_folder, f"media_{media_id}"), exist_ok=True)

            file_path = os.path.join(self.settings.query_dataset_folder, f"media_{media_id}", f"supporting_sources.json")
            
            # Convert SupportingSource objects to dictionaries
            sources_data = [source.to_dict() for source in supporting_sources]
            
            with open(file_path, "w", encoding='utf-8') as f:
                json.dump(sources_data, f, indent=2, ensure_ascii=False)
            
            print(f"Saved {len(supporting_sources)} supporting sources to {file_path}")
        except Exception as e:
            print(f"Error saving supporting sources: {e}")
    
    def _load_supporting_sources(self, media_id: str) -> List[SupportingSource]:
        """Load supporting sources from file"""
        try:
            file_path = os.path.join(self.settings.query_dataset_folder, f"media_{media_id}", f"supporting_sources.json")
            
            if not os.path.exists(file_path):
                return None
            
            with open(file_path, "r", encoding='utf-8') as f:
                sources_data = json.load(f)
            
            # Convert dictionaries back to SupportingSource objects
            supporting_sources = [SupportingSource.from_dict(data) for data in sources_data]
            
            print(f"Loaded {len(supporting_sources)} supporting sources from {file_path}")
            return supporting_sources
        except Exception as e:
            print(f"Error loading supporting sources: {e}")
            return None
    
    def detect_web(self, image: str):
        client = vision.ImageAnnotatorClient()
        image = vision.Image(content=image)
        response = client.web_detection(image=image, max_results=10)
        annotations = response.web_detection
        
        return annotations
        
    async def get_links(self, media: List[str], media_id: str, media_url: Optional[str] = None) -> Tuple[List[str], List[str]]:
        full_matching_links, partial_matching_links = self._load_links(media_id)
        if full_matching_links:
            return full_matching_links, partial_matching_links
        
        full_matching_links = set() # Use set to avoid duplicates
        partial_matching_links = set()
        for image in media:
            annotations = await asyncio.get_event_loop().run_in_executor(
                None, self.detect_web, image
            )
            for page in annotations.pages_with_matching_images:
                if page.url.startswith("https://x.com/"):
                    page.url = page.url.replace("https://x.com/", "https://twitter.com/")
                
                if page.full_matching_images:
                    full_matching_links.add(page.url)
                elif page.partial_matching_images:
                    partial_matching_links.add(page.url)
        
        if media_url:
            full_matching_links.add(media_url)
        
        return list(full_matching_links), list(partial_matching_links)
    
    def scrape_tweet(self, url: str):
        _xhr_calls = []

        def intercept_response(response):
            if response.request.resource_type == "xhr":
                _xhr_calls.append(response)

        with sync_playwright() as pw: # Use async_playwright
            browser = pw.chromium.launch(headless=True) # Await launch
            try:
                context = browser.new_context() # Await new_context
                page = context.new_page() # Await new_page
                print(f"Scraping tweet: {url}")
                page.on("response", intercept_response)
                page.goto(url) # Await goto
                page.wait_for_selector("[data-testid='tweet']", timeout=10000) # Await wait_for_selector
                tweet_calls = [f for f in _xhr_calls if "TweetResultByRestId" in f.url]
                for xhr in tweet_calls:
                    try:
                        data = xhr.json()
                        return data['data']['tweetResult']['result']
                    except (KeyError, json.JSONDecodeError) as e:
                        print(f"Error parsing tweet data: {e}")
                        continue
                
                return None
            except Exception as e:
                print(f"Error in scrape_tweet: {e}")
                return None
            finally:
                browser.close()
    
    async def get_supporting_sources(self, media: List[str], media_id: str, media_url: Optional[str] = None) -> List[SupportingSource]:
        # Check if supporting sources are already in the database
        supporting_sources = self._load_supporting_sources(media_id)
        if supporting_sources:
            return supporting_sources
        
        full_matching_links, partial_matching_links = await self.get_links(media, media_id, media_url)
        self._save_links(full_matching_links, partial_matching_links, media_id)
        
        # Use newspaper to get the supporting sources
        supporting_sources = []
        for link in full_matching_links:
            try:
                article = Article(link)
                await asyncio.get_event_loop().run_in_executor(None, article.download)
                await asyncio.get_event_loop().run_in_executor(None, article.parse)
                supporting_sources.append(SupportingSource(
                    title=article.title, 
                    content=article.text, 
                    author=article.authors, 
                    source=link, 
                    date=article.publish_date
                ))
            except Exception as e:
                domain = urlparse(link).netloc
                if domain in ["x.com", "twitter.com"]:
                    try:
                        print(f"Scraping tweet: {link}")
                        tweet = await asyncio.get_event_loop().run_in_executor(None, self.scrape_tweet, link)
                        
                        if tweet: # Check if tweet data was successfully scraped
                            try:
                                with open("tweet.json", "w") as f:
                                    json.dump(tweet, f)
                                author = tweet['core']['user_results']['result']['core']['name']
                                date = tweet['legacy']['created_at']
                                content = tweet['legacy']['full_text']
                                
                                supporting_sources.append(SupportingSource(
                                    content=content, 
                                    author=author, 
                                    source=link, 
                                    date=date
                                ))
                            except KeyError as ke:
                                print(f"Error extracting tweet data from {link}: missing key {ke}")
                    except Exception as e:
                        print(f"Error scraping tweet {link}: {e}")
                else:
                    print(f"Error processing link {link}: {e}")
        
        self._save_supporting_sources(supporting_sources, media_id)
        
        return supporting_sources
        