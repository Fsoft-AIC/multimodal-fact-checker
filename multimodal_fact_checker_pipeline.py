#!/usr/bin/env python3
"""
Multimodal Fact-Checker Pipeline Integration
===========================================

A unified pipeline integrating all verification services for multimedia authenticity
and context verification as described in the ACM MM 2025 paper:
"Fact-Checking at Scale: Multimodal AI for Authenticity and Context Verification in Online Media"

This pipeline orchestrates the four core verification services:
1. Geolocation ("Where?") - G3 Framework
2. Temporal Analysis ("When?") - Timestamp Detection
3. AI-Generated Visual Detection - AIGVDet
4. Report Generation - Evidence Aggregation and Summary
"""

import asyncio
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Union
import requests
from dataclasses import dataclass

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class VerificationResult:
    """Container for verification results from all services"""
    geolocation: Optional[Dict] = None
    timestamp: Optional[Dict] = None
    ai_detection: Optional[Dict] = None
    report: Optional[Dict] = None
    processing_time: float = 0.0
    errors: List[str] = None

    def __post_init__(self):
        if self.errors is None:
            self.errors = []

class MultimodalFactCheckerPipeline:
    """
    Unified pipeline for multimodal fact-checking and verification.
    
    Integrates the four core verification services:
    - G3 Geolocation Service
    - Timestamp Detection Service  
    - AIGVDet Authenticity Detection
    - Report Generation Service
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the pipeline with service configurations.
        
        Args:
            config: Configuration dictionary with service endpoints and settings
        """
        self.config = config or self._load_default_config()
        self.services = {
            'geolocation': self.config.get('geolocation_url', 'http://localhost:8000'),
            'timestamp': self.config.get('timestamp_url', 'http://localhost:8001'),  
            'ai_detection': self.config.get('ai_detection_url', 'http://localhost:8002'),
            'report': self.config.get('report_url', 'http://localhost:8003')
        }
        
        logger.info("Pipeline initialized with services: %s", list(self.services.keys()))

    def _load_default_config(self) -> Dict:
        """Load default configuration for services"""
        return {
            'geolocation_url': 'http://localhost:8000',
            'timestamp_url': 'http://localhost:8001',
            'ai_detection_url': 'http://localhost:8002', 
            'report_url': 'http://localhost:8003',
            'timeout': 300,  # 5 minutes
            'max_retries': 3,
            'enable_parallel_processing': True
        }

    async def verify_multimedia(
        self, 
        media_files: List[Union[str, Path]], 
        metadata: Dict,
        services: Optional[List[str]] = None
    ) -> VerificationResult:
        """
        Execute the complete multimedia verification pipeline.
        
        Args:
            media_files: List of paths to media files (images/videos)
            metadata: JSON metadata containing title, description, location, etc.
            services: Optional list of specific services to run
            
        Returns:
            VerificationResult containing all verification outputs
        """
        start_time = time.time()
        result = VerificationResult()
        
        # Default to all services if none specified
        if services is None:
            services = ['geolocation', 'timestamp', 'ai_detection', 'report']
            
        logger.info("Starting verification pipeline for %d media files", len(media_files))
        logger.info("Enabled services: %s", services)
        
        try:
            # Phase 1: Parallel execution of core verification services
            if self.config.get('enable_parallel_processing', True):
                tasks = []
                
                if 'geolocation' in services:
                    tasks.append(self._run_geolocation_service(media_files, metadata))
                if 'timestamp' in services:
                    tasks.append(self._run_timestamp_service(media_files, metadata))
                if 'ai_detection' in services:
                    tasks.append(self._run_ai_detection_service(media_files, metadata))
                    
                # Execute services in parallel
                if tasks:
                    results = await asyncio.gather(*tasks, return_exceptions=True)
                    
                    # Process results
                    service_names = [s for s in ['geolocation', 'timestamp', 'ai_detection'] if s in services]
                    for i, service_result in enumerate(results):
                        service_name = service_names[i]
                        if isinstance(service_result, Exception):
                            error_msg = f"{service_name} service failed: {service_result}"
                            result.errors.append(error_msg)
                            logger.error(error_msg)
                        else:
                            setattr(result, service_name.replace('-', '_'), service_result)
                            logger.info("%s service completed successfully", service_name)
            else:
                # Sequential execution
                if 'geolocation' in services:
                    result.geolocation = await self._run_geolocation_service(media_files, metadata)
                if 'timestamp' in services:
                    result.timestamp = await self._run_timestamp_service(media_files, metadata)
                if 'ai_detection' in services:
                    result.ai_detection = await self._run_ai_detection_service(media_files, metadata)
            
            # Phase 2: Report Generation (depends on previous services)
            if 'report' in services:
                try:
                    result.report = await self._run_report_service(
                        media_files, metadata, result
                    )
                    logger.info("Report generation completed successfully")
                except Exception as e:
                    error_msg = f"Report service failed: {e}"
                    result.errors.append(error_msg)
                    logger.error(error_msg)
            
            result.processing_time = time.time() - start_time
            logger.info("Pipeline completed in %.2f seconds", result.processing_time)
            
            return result
            
        except Exception as e:
            error_msg = f"Pipeline execution failed: {e}"
            result.errors.append(error_msg)
            logger.error(error_msg)
            result.processing_time = time.time() - start_time
            return result

    async def _run_geolocation_service(self, media_files: List[Union[str, Path]], metadata: Dict) -> Dict:
        """
        Execute the G3 geolocation service.
        
        Implements the "Where?" component using the G3 framework for geographic 
        location prediction from visual content.
        """
        logger.info("Running geolocation service...")
        
        try:
            # Prepare files for upload
            files = []
            for media_path in media_files:
                path = Path(media_path)
                if path.exists():
                    with open(path, 'rb') as f:
                        files.append(('files', (path.name, f.read(), self._get_mime_type(path))))
            
            # Add metadata file
            metadata_json = json.dumps(metadata).encode('utf-8')
            files.append(('files', ('metadata.json', metadata_json, 'application/json')))
            
            # Make API request to G3 service
            response = await self._make_request(
                method='POST',
                url=f"{self.services['geolocation']}/g3/predict",
                files=files
            )
            
            return response
            
        except Exception as e:
            logger.error("Geolocation service error: %s", e)
            raise

    async def _run_timestamp_service(self, media_files: List[Union[str, Path]], metadata: Dict) -> Dict:
        """
        Execute the timestamp detection service.
        
        Implements the "When?" component for detecting capture/recording time
        of multimedia content using metadata analysis and reverse image search.
        """
        logger.info("Running timestamp detection service...")
        
        try:
            # Prepare files for upload
            files = []
            for media_path in media_files:
                path = Path(media_path)
                if path.exists():
                    with open(path, 'rb') as f:
                        files.append(('files', (path.name, f.read(), self._get_mime_type(path))))
            
            # Add metadata file
            metadata_json = json.dumps(metadata).encode('utf-8')
            
            # Make API request to timestamp service
            response = await self._make_request(
                method='POST',
                url=f"{self.services['timestamp']}/analyze/",
                files=files,
                data={'metadata_file': metadata_json}
            )
            
            return response
            
        except Exception as e:
            logger.error("Timestamp service error: %s", e)
            raise

    async def _run_ai_detection_service(self, media_files: List[Union[str, Path]], metadata: Dict) -> Dict:
        """
        Execute the AIGVDet authenticity detection service.
        
        Implements AI-generated content detection using spatial and temporal
        analysis for determining video authenticity.
        """
        logger.info("Running AI detection service...")
        
        try:
            results = []
            
            for media_path in media_files:
                path = Path(media_path)
                if not path.exists():
                    continue
                    
                # Create temporary output file
                with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as tmp_out:
                    output_path = tmp_out.name
                
                try:
                    # Execute AIGVDet directly (command-line interface)
                    import subprocess
                    
                    cmd = [
                        'python', 
                        'modules/AIGVDet/main.py',
                        '--input_path', str(path),
                        '--output_json', output_path
                    ]
                    
                    process = await asyncio.create_subprocess_exec(
                        *cmd,
                        cwd=Path.cwd(),
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE
                    )
                    
                    stdout, stderr = await process.communicate()
                    
                    if process.returncode == 0:
                        # Read results
                        with open(output_path, 'r') as f:
                            file_result = json.load(f)
                        results.append(file_result)
                    else:
                        logger.error("AIGVDet failed for %s: %s", path, stderr.decode())
                        
                finally:
                    # Cleanup temporary file
                    if os.path.exists(output_path):
                        os.unlink(output_path)
            
            return {'results': results}
            
        except Exception as e:
            logger.error("AI detection service error: %s", e)
            raise

    async def _run_report_service(
        self, 
        media_files: List[Union[str, Path]], 
        metadata: Dict, 
        verification_results: VerificationResult
    ) -> Dict:
        """
        Execute the report generation service.
        
        Aggregates evidence from all verification services and generates
        structured reports for both expert analysts and general users.
        """
        logger.info("Running report generation service...")
        
        try:
            # Prepare comprehensive data for report generation
            report_data = {
                'metadata': metadata,
                'media_files': [str(p) for p in media_files],
                'verification_results': {
                    'geolocation': verification_results.geolocation,
                    'timestamp': verification_results.timestamp,
                    'ai_detection': verification_results.ai_detection
                },
                'processing_time': verification_results.processing_time,
                'errors': verification_results.errors
            }
            
            # Make API request to report service
            response = await self._make_request(
                method='POST',
                url=f"{self.services['report']}/v1/generate-report",
                json=report_data
            )
            
            return response
            
        except Exception as e:
            logger.error("Report service error: %s", e)
            raise

    async def _make_request(
        self, 
        method: str, 
        url: str, 
        files: Optional[List] = None,
        data: Optional[Dict] = None,
        json: Optional[Dict] = None
    ) -> Dict:
        """Make HTTP request to service with retry logic"""
        
        max_retries = self.config.get('max_retries', 3)
        timeout = self.config.get('timeout', 300)
        
        for attempt in range(max_retries):
            try:
                if method.upper() == 'POST':
                    if files:
                        # Use requests for file uploads
                        response = requests.post(url, files=files, timeout=timeout)
                    elif json:
                        response = requests.post(url, json=json, timeout=timeout)
                    elif data:
                        response = requests.post(url, data=data, timeout=timeout)
                    else:
                        response = requests.post(url, timeout=timeout)
                else:
                    response = requests.get(url, timeout=timeout)
                
                response.raise_for_status()
                return response.json()
                
            except requests.exceptions.RequestException as e:
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt  # Exponential backoff
                    logger.warning("Request failed (attempt %d/%d), retrying in %d seconds: %s", 
                                 attempt + 1, max_retries, wait_time, e)
                    await asyncio.sleep(wait_time)
                else:
                    logger.error("Request failed after %d attempts: %s", max_retries, e)
                    raise

    def _get_mime_type(self, path: Path) -> str:
        """Get MIME type for file based on extension"""
        ext = path.suffix.lower()
        mime_types = {
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg', 
            '.png': 'image/png',
            '.mp4': 'video/mp4',
            '.avi': 'video/avi',
            '.mov': 'video/quicktime',
            '.json': 'application/json'
        }
        return mime_types.get(ext, 'application/octet-stream')

    def check_service_health(self) -> Dict[str, bool]:
        """Check health status of all services"""
        health_status = {}
        
        for service_name, service_url in self.services.items():
            try:
                response = requests.get(f"{service_url}/health", timeout=10)
                health_status[service_name] = response.status_code == 200
            except:
                health_status[service_name] = False
                
        return health_status

    def generate_summary_report(self, result: VerificationResult) -> Dict:
        """
        Generate a comprehensive summary report from verification results.
        
        This implements the evidence aggregation and reporting component
        described in the paper, producing both expert and public-friendly summaries.
        """
        summary = {
            'verification_summary': {
                'overall_status': 'completed' if not result.errors else 'completed_with_errors',
                'processing_time_seconds': round(result.processing_time, 2),
                'services_executed': [],
                'errors': result.errors
            },
            'authenticity_assessment': {},
            'contextual_verification': {},
            'evidence_sources': [],
            'expert_analysis': {},
            'public_summary': {}
        }
        
        # Analyze geolocation results
        if result.geolocation:
            summary['verification_summary']['services_executed'].append('geolocation')
            if 'prediction' in result.geolocation:
                pred = result.geolocation['prediction']
                summary['contextual_verification']['location'] = {
                    'predicted_location': pred.get('location'),
                    'coordinates': {
                        'latitude': pred.get('latitude'),
                        'longitude': pred.get('longitude')
                    },
                    'confidence': 'high' if pred.get('evidence') else 'medium'
                }
                
                # Extract evidence sources
                if pred.get('evidence'):
                    for evidence in pred['evidence']:
                        summary['evidence_sources'].extend(evidence.get('references', []))
        
        # Analyze timestamp results  
        if result.timestamp:
            summary['verification_summary']['services_executed'].append('timestamp')
            if 'results' in result.timestamp:
                for ts_result in result.timestamp['results']:
                    if ts_result.get('timestamp'):
                        summary['contextual_verification']['temporal'] = {
                            'estimated_timestamp': ts_result['timestamp'],
                            'source_url': ts_result.get('source'),
                            'confidence_score': ts_result.get('confidence', 0.0)
                        }
                        break
        
        # Analyze AI detection results
        if result.ai_detection:
            summary['verification_summary']['services_executed'].append('ai_detection')
            if 'results' in result.ai_detection:
                ai_results = result.ai_detection['results']
                if ai_results:
                    # Aggregate authenticity scores
                    authentic_scores = []
                    synthetic_scores = []
                    
                    for video_result in ai_results:
                        for video_id, detection in video_result.items():
                            if 'authentic_confidence_score' in detection:
                                authentic_scores.append(detection['authentic_confidence_score'])
                            if 'synthetic_confidence_score' in detection:
                                synthetic_scores.append(detection['synthetic_confidence_score'])
                    
                    if authentic_scores and synthetic_scores:
                        avg_authentic = sum(authentic_scores) / len(authentic_scores)
                        avg_synthetic = sum(synthetic_scores) / len(synthetic_scores)
                        
                        summary['authenticity_assessment'] = {
                            'likely_authentic': avg_authentic > avg_synthetic,
                            'authenticity_confidence': round(avg_authentic, 3),
                            'synthetic_confidence': round(avg_synthetic, 3),
                            'assessment': 'authentic' if avg_authentic > 0.5 else 'potentially_synthetic'
                        }
        
        # Generate expert analysis
        if result.report and 'analysis' in result.report:
            summary['expert_analysis'] = result.report['analysis']
        
        # Generate public summary
        summary['public_summary'] = self._generate_public_summary(summary)
        
        return summary

    def _generate_public_summary(self, detailed_summary: Dict) -> Dict:
        """Generate simplified summary for public consumption"""
        
        status = detailed_summary['verification_summary']['overall_status']
        authenticity = detailed_summary.get('authenticity_assessment', {})
        location = detailed_summary.get('contextual_verification', {}).get('location', {})
        temporal = detailed_summary.get('contextual_verification', {}).get('temporal', {})
        
        # Simple status
        if status == 'completed':
            overall_status = 'Verification completed successfully'
        else:
            overall_status = 'Verification completed with some limitations'
        
        # Authenticity assessment
        if authenticity:
            if authenticity.get('likely_authentic', False):
                auth_status = 'Content appears to be authentic'
            else:
                auth_status = 'Content may be artificially generated'
        else:
            auth_status = 'Authenticity could not be determined'
        
        # Location summary
        location_summary = 'Location not determined'
        if location.get('predicted_location'):
            location_summary = f"Likely location: {location['predicted_location']}"
        
        # Time summary  
        time_summary = 'Creation time not determined'
        if temporal.get('estimated_timestamp'):
            time_summary = f"Estimated creation time: {temporal['estimated_timestamp']}"
        
        return {
            'overall_status': overall_status,
            'authenticity': auth_status,
            'location': location_summary,
            'timing': time_summary,
            'key_findings': [
                f"Processing completed in {detailed_summary['verification_summary']['processing_time_seconds']} seconds",
                f"Services used: {', '.join(detailed_summary['verification_summary']['services_executed'])}",
                f"Evidence sources found: {len(detailed_summary['evidence_sources'])}"
            ]
        }


async def main():
    """
    Example usage of the Multimodal Fact-Checker Pipeline
    """
    # Initialize pipeline
    pipeline = MultimodalFactCheckerPipeline()
    
    # Check service health
    health = pipeline.check_service_health()
    logger.info("Service health: %s", health)
    
    # Example metadata (as would be provided in JSON format)
    metadata = {
        "title": "Breaking: Incident at City Center",
        "description": "Video shows emergency response at downtown location",
        "location": "Downtown Area, Major City", 
        "category": "news",
        "violence_level": "low",
        "social_media_links": ["https://example.com/post123"]
    }
    
    # Example media files
    media_files = [
        "example_video.mp4",
        "example_image.jpg"
    ]
    
    try:
        # Run verification pipeline
        result = await pipeline.verify_multimedia(media_files, metadata)
        
        # Generate comprehensive summary
        summary = pipeline.generate_summary_report(result)
        
        # Output results
        print("\n" + "="*80)
        print("MULTIMODAL FACT-CHECKER PIPELINE RESULTS")
        print("="*80)
        print(json.dumps(summary, indent=2))
        
        if result.errors:
            print("\nERRORS ENCOUNTERED:")
            for error in result.errors:
                print(f"- {error}")
                
    except Exception as e:
        logger.error("Pipeline execution failed: %s", e)


if __name__ == "__main__":
    # Run the example
    asyncio.run(main())