import os
import hashlib
import requests
import pdfplumber
from nrsc_crawler.utils.logger import setup_logger

logger = setup_logger(__name__)

class PDFParser:
    """Manages downloading and extracting text from PDFs with deduplication."""
    
    def __init__(self, pdf_dir: str):
        self.pdf_dir = pdf_dir
        self.pdf_hashes = set()
        os.makedirs(self.pdf_dir, exist_ok=True)
        
    def download_and_extract(self, pdf_url: str) -> dict:
        """Download a PDF and extract text."""
        try:
            logger.info(f"Processing PDF: {pdf_url}")
            
            response = requests.get(pdf_url, timeout=30)
            response.raise_for_status()
            
            # Content Hash
            pdf_hash = hashlib.md5(response.content).hexdigest()
            if pdf_hash in self.pdf_hashes:
                logger.info(f"PDF is duplicate (matching hash), skipping: {pdf_url}")
                return {
                    "status": "duplicate",
                    "url": pdf_url
                }
            
            self.pdf_hashes.add(pdf_hash)
            
            # Filename handling
            pdf_url_part = pdf_url.split('/')[-1]
            pdf_filename = pdf_url_part.split('?')[0] if '?' in pdf_url_part else pdf_url_part
            
            if not pdf_filename or pdf_filename == '':
                pdf_filename = pdf_hash + '.pdf'
            elif not pdf_filename.lower().endswith('.pdf'):
                pdf_filename = pdf_filename + '.pdf'
            
            pdf_path = os.path.join(self.pdf_dir, pdf_filename)
            
            # Conflict handling
            if os.path.exists(pdf_path):
                base_name, ext = os.path.splitext(pdf_filename)
                counter = 1
                while os.path.exists(os.path.join(self.pdf_dir, f"{base_name}_{counter}{ext}")):
                    counter += 1
                pdf_filename = f"{base_name}_{counter}{ext}"
                pdf_path = os.path.join(self.pdf_dir, pdf_filename)
                logger.info(f"Filename conflict, renamed to: {pdf_filename}")
            
            # Write to disk
            with open(pdf_path, 'wb') as f:
                f.write(response.content)
            
            file_size = len(response.content)
            logger.info(f"PDF saved: {pdf_filename} ({file_size} bytes)")
            
            # Extraction
            pdf_text = ""
            pdf_title = ""
            
            try:
                with pdfplumber.open(pdf_path) as pdf:
                    if pdf.metadata and pdf.metadata.get('Title'):
                        pdf_title = pdf.metadata['Title']
                    
                    for page_num, page in enumerate(pdf.pages):
                        pdf_text += f"\n--- Page {page_num + 1} ---\n"
                        pdf_text += page.extract_text() or ""
                
                logger.info(f"PDF text extracted: {len(pdf_text)} characters")
                
                return {
                    "filename": pdf_filename,
                    "title": pdf_title,
                    "text": pdf_text,
                    "file_size": file_size,
                    "status": "success",
                    "url": pdf_url
                }
            except Exception as e:
                logger.error(f"Error extracting PDF text: {e}")
                return {
                    "filename": pdf_filename,
                    "status": "extraction_failed",
                    "error": str(e),
                    "url": pdf_url
                }
                
        except Exception as e:
            logger.error(f"Error downloading PDF {pdf_url}: {e}")
            return {
                "status": "download_failed",
                "error": str(e),
                "url": pdf_url
            }
