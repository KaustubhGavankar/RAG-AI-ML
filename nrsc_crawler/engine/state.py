import os
import json
from collections import deque
from nrsc_crawler.utils.logger import setup_logger
from nrsc_crawler.utils.helpers import is_valid_url

logger = setup_logger(__name__)

class CrawlState:
    """Manages visited URLs, the queue, and progress saving/loading."""
    
    def __init__(self, output_dir: str, parquet_dir: str, allowed_domains: list):
        self.output_dir = output_dir
        self.parquet_dir = parquet_dir
        self.allowed_domains = allowed_domains
        
        self.visited_urls = set()
        self.to_visit = deque()
        self.failed_urls = []
        self.page_hashes = set()
        
        self.visited_urls_file = os.path.join(self.output_dir, 'visited_urls.txt')
        self.page_counter = 0
        
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.parquet_dir, exist_ok=True)
        
    def load_progress(self):
        """Load previously visited URLs from file and existing data."""
        try:
            discovered_links = set()
            
            if os.path.exists(self.visited_urls_file):
                with open(self.visited_urls_file, 'r', encoding='utf-8') as f:
                    self.visited_urls = set(line.strip() for line in f if line.strip())
                logger.info(f"Loaded {len(self.visited_urls)} previously visited URLs from file")
                
            # If using parquet, we might not load dynamically discovered links from past parquets easily without pandas.
            # Usually we rely on visited_urls.txt for resuming.
                
        except Exception as e:
            logger.warning(f"Could not load progress: {e}")
            
    def save_progress(self):
        """Save visited URLs to file for persistence."""
        try:
            with open(self.visited_urls_file, 'w', encoding='utf-8') as f:
                for url in sorted(self.visited_urls):
                    f.write(url + '\n')
        except Exception as e:
            logger.warning(f"Could not save progress: {e}")
            
    def mark_visited(self, url: str):
        self.visited_urls.add(url)
        
    def mark_failed(self, url: str):
        self.failed_urls.append(url)
        
    def add_to_queue(self, urls: list):
        """Add new undiscovered urls to the queue"""
        added = 0
        for url in urls:
            if url not in self.to_visit and url not in self.visited_urls:
                self.to_visit.append(url)
                added += 1
        return added
