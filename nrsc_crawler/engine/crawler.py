import os
import time
import pyarrow as pa
import pyarrow.parquet as pq
from datetime import datetime
from nrsc_crawler.engine.browser import BrowserManager
from nrsc_crawler.engine.state import CrawlState
from nrsc_crawler.parsers.page_parser import PageParser
from nrsc_crawler.parsers.pdf_parser import PDFParser
from nrsc_crawler.utils.helpers import generate_hash
from nrsc_crawler.utils.logger import setup_logger

logger = setup_logger(__name__)

class RestrictedNRSCCrawler:
    """Main Crawler logic orchestrating components."""
    
    def __init__(self, config: dict):
        self.config = config
        
        # General configs
        self.allowed_domains = config['crawler']['allowed_domains']
        self.max_pages = config['crawler'].get('max_pages')
        
        # Storage configs
        self.output_dir = config['storage']['output_dir']
        self.parquet_dir = os.path.join(self.output_dir, config['storage']['parquet_dir'])
        self.pdf_dir = os.path.join(self.output_dir, config['storage']['pdf_dir'])
        
        # Initialize components
        self.state = CrawlState(self.output_dir, self.parquet_dir, self.allowed_domains)
        self.browser = BrowserManager(config['browser'])
        self.page_parser = PageParser(self.allowed_domains)
        self.pdf_parser = PDFParser(self.pdf_dir)
        
        self.state.load_progress()
        
        # Buffers for writing to Parquet in batches
        self.pages_buffer = []
        self.pdfs_buffer = []
        self.batch_size = 10  # Save every 10 pages
        
    def _is_duplicate_content(self, full_text: str) -> bool:
        """Check if page content is duplicate based on hash"""
        content_hash = generate_hash(full_text)
        if content_hash in self.state.page_hashes:
            return True
        self.state.page_hashes.add(content_hash)
        return False
        
    def _flush_parquet_buffers(self):
        """Write current buffers appending to a single Parquet file."""
        if not self.pages_buffer and not self.pdfs_buffer:
            return
            
        pages_file = os.path.join(self.parquet_dir, "pages.parquet")
        pdfs_file = os.path.join(self.parquet_dir, "pdfs.parquet")
        
        if self.pages_buffer:
            table_pages = pa.Table.from_pylist(self.pages_buffer)
            if os.path.exists(pages_file):
                existing_table = pq.read_table(pages_file)
                table_pages = pa.concat_tables([existing_table, table_pages])
            pq.write_table(table_pages, pages_file)
            self.pages_buffer.clear()
            logger.info(f"Saved/Updated total {table_pages.num_rows} pages in {pages_file}")
            
        if self.pdfs_buffer:
            table_pdfs = pa.Table.from_pylist(self.pdfs_buffer)
            if os.path.exists(pdfs_file):
                existing_table = pq.read_table(pdfs_file)
                table_pdfs = pa.concat_tables([existing_table, table_pdfs])
            pq.write_table(table_pdfs, pdfs_file)
            self.pdfs_buffer.clear()
            logger.info(f"Saved/Updated total {table_pdfs.num_rows} PDFs in {pdfs_file}")

    def crawl_page(self, url: str):
        """Crawl a single page, extract data, and save."""
        if url in self.state.visited_urls:
            return None
            
        try:
            html = self.browser.fetch_page(url)
            if not html:
                self.state.mark_failed(url)
                return None
                
            content, soup = self.page_parser.parse_content(html, url)
            
            if self._is_duplicate_content(content['full_text']):
                logger.info(f"Duplicate content detected, skipping: {url}")
                self.state.mark_visited(url)
                return None
                
            page_data = {
                "source_url": url,
                "title": content['title'],
                "meta_description": content['meta_description'],
                "full_text_content": content['full_text'],
                "visited_at": datetime.now().isoformat()
            }
            
            self.pages_buffer.append(page_data)
            
            # Process PDFs
            for pdf_link in content['pdf_links']:
                pdf_result = self.pdf_parser.download_and_extract(pdf_link['url'])
                
                pdf_data = {
                    "source_page_url": url,
                    "pdf_url": pdf_link['url'],
                    "link_text": pdf_link['text'],
                    "filename": pdf_result.get('filename', ''),
                    "local_path": os.path.join(self.pdf_dir, pdf_result.get('filename', '')) if pdf_result.get('filename') else '',
                    "text_content": pdf_result.get('text', ''),
                    "status": pdf_result.get('status', ''),
                    "file_size": pdf_result.get('file_size', 0),
                    "scraped_at": datetime.now().isoformat()
                }
                self.pdfs_buffer.append(pdf_data)
            
            if len(self.pages_buffer) >= self.batch_size:
                self._flush_parquet_buffers()
                    
            self.state.mark_visited(url)
            logger.info(f"✓ Crawled: {url}")
            
            return soup
            
        except Exception as e:
            logger.error(f"Error crawling {url}: {e}")
            self.state.mark_failed(url)
            return None

    def run(self):
        """Main loop to process queue."""
        start_urls = self.config['crawler'].get('start_urls', [])
        self.state.add_to_queue(start_urls)
        
        pages_crawled = 0
        total_discovered = 0
        
        logger.info(f"\nStarting RESTRICTED crawl from {len(start_urls)} entry points")
        for url in start_urls:
            logger.info(f"  - {url}")
            
        while self.state.to_visit:
            if self.max_pages and pages_crawled >= self.max_pages:
                logger.info(f"Reached max pages limit: {self.max_pages}")
                break
                
            url = self.state.to_visit.popleft()
            
            if url in self.state.visited_urls:
                continue
                
            logger.info(f"\n{'='*80}")
            logger.info(f"Crawling [{pages_crawled + 1}]: {url}")
            logger.info(f"Queue: {len(self.state.to_visit)} | Discovered: {total_discovered}")
            logger.info(f"{'='*80}")
            
            soup = self.crawl_page(url)
            if soup:
                pages_crawled += 1
                try:
                    new_links = self.page_parser.discover_links(soup, url, self.state.visited_urls)
                    added = self.state.add_to_queue(new_links)
                    total_discovered += added
                    if added > 0:
                        logger.info(f"[+] Added {added} new links (Queue now: {len(self.state.to_visit)})")
                except Exception as e:
                    logger.error(f"Error discovering links: {e}")
            else:
                logger.warning("Failed to crawl page")
                
            if pages_crawled % 5 == 0:
                self.state.save_progress()
                self._flush_parquet_buffers()
                logger.info(f"[PROGRESS] {pages_crawled} pages saved")
                
            time.sleep(0.3)
            
        self._flush_parquet_buffers()
        self.state.save_progress()
        self.print_stats(pages_crawled, total_discovered)
        
    def print_stats(self, pages_crawled, total_discovered):
        parquet_count = len([f for f in os.listdir(self.parquet_dir) if f.endswith('.parquet')]) if os.path.exists(self.parquet_dir) else 0
        pdf_count = len(os.listdir(self.pdf_dir)) if os.path.exists(self.pdf_dir) else 0
        
        logger.info(f"\n{'='*80}")
        logger.info("RESTRICTED CRAWL COMPLETE")
        logger.info("="*80)
        logger.info(f"Pages crawled this session: {pages_crawled}")
        logger.info(f"Total discovered this session: {total_discovered}")
        logger.info(f"Failed URLs total: {len(self.state.failed_urls)}")
        logger.info(f"Remaining in queue: {len(self.state.to_visit)}")
        logger.info(f"Total Parquet files saved: {parquet_count}")
        logger.info(f"Total PDFs downloaded: {pdf_count}")
        logger.info(f"Unique PDFs (hashes): {len(self.pdf_parser.pdf_hashes)}")
        logger.info(f"Unique Pages (hashes): {len(self.state.page_hashes)}")
        logger.info(f"Parquet data saved to: {os.path.abspath(self.parquet_dir)}")
        logger.info(f"PDFs saved to: {os.path.abspath(self.pdf_dir)}")
        logger.info("="*80)
        
    def close(self):
        """Cleanup resources."""
        self._flush_parquet_buffers()
        self.browser.close()
