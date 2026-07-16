import re
from urllib.parse import urljoin
from bs4 import BeautifulSoup
from nrsc_crawler.utils.helpers import normalize_url, is_valid_url

class PageParser:
    """Handles HTML parsing and extracting content from pages."""
    
    def __init__(self, allowed_domains):
        self.allowed_domains = allowed_domains

    def parse_content(self, html: str, url: str) -> dict:
        """Extract FULL page content from HTML string."""
        soup = BeautifulSoup(html, 'html.parser')
        
        content = {
            "title": self.extract_title(soup),
            "meta_description": self.extract_meta_description(soup),
            "full_text": "",
            "headings": [],
            "paragraphs": [],
            "links": [],
            "tables": [],
            "pdf_links": [],
            "images": []
        }
        
        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()
            
        full_text_parts = []
        
        # Headings
        for i, heading in enumerate(soup.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6'])):
            text = heading.get_text(strip=True)
            if text:
                content["headings"].append({"level": heading.name, "text": text, "position": i})
                full_text_parts.append(f"\n## {text}\n")
                
        # Paragraphs
        for i, para in enumerate(soup.find_all('p')):
            text = para.get_text(strip=True)
            if text and len(text) > 10:
                content["paragraphs"].append({"text": text, "position": i})
                full_text_parts.append(text)
                
        # Links and PDF links
        for link in soup.find_all('a', href=True):
            link_text = link.get_text(strip=True)
            link_url = link.get('href', '')
            if link_url:
                normalized_url = normalize_url(urljoin(url, link_url))
                link_data = {
                    "text": link_text,
                    "url": normalized_url,
                    "full_url": link.get('href', '')
                }
                content["links"].append(link_data)
                
                if link_url.lower().endswith('.pdf'):
                    content["pdf_links"].append(link_data)
                    
        # Tables
        for table_idx, table in enumerate(soup.find_all('table')):
            table_data = []
            for row in table.find_all('tr'):
                row_data = [cell.get_text(strip=True) for cell in row.find_all(['td', 'th'])]
                table_data.append(row_data)
            if table_data:
                content["tables"].append({"table_number": table_idx, "data": table_data})
                full_text_parts.append(f"\nTable {table_idx}:\n" + str(table_data))
                
        # Images
        for img in soup.find_all('img'):
            img_src = img.get('src', '')
            if img_src:
                content["images"].append({
                    "src": normalize_url(urljoin(url, img_src)), 
                    "alt": img.get('alt', '')
                })
                
        content["full_text"] = "\n".join(full_text_parts)
        return content, soup

    def discover_links(self, soup: BeautifulSoup, current_url: str, visited: set) -> list:
        """Discover links on a page, returning unvisited valid links."""
        links = []
        
        for link in soup.find_all('a', href=True):
            href = link.get('href', '')
            if href:
                normalized = normalize_url(urljoin(current_url, href))
                if is_valid_url(normalized, self.allowed_domains) and normalized not in visited:
                    links.append(normalized)
                    
        # URLs in onclick attributes
        for element in soup.find_all(onclick=True):
            onclick = element.get('onclick', '')
            urls_in_onclick = re.findall(r"['\"]([^'\"]*\.php[^'\"]*)['\"]", onclick)
            for url in urls_in_onclick:
                normalized = normalize_url(urljoin(current_url, url))
                if is_valid_url(normalized, self.allowed_domains) and normalized not in visited:
                    links.append(normalized)
                    
        return list(set(links))

    def extract_title(self, soup: BeautifulSoup) -> str:
        """Extract page title."""
        title_tag = soup.find('title')
        if title_tag:
            return title_tag.get_text(strip=True)
        h1 = soup.find('h1')
        if h1:
            return h1.get_text(strip=True)
        return "Unknown"
        
    def extract_meta_description(self, soup: BeautifulSoup) -> str:
        """Extract meta description."""
        meta = soup.find('meta', attrs={'name': 'description'})
        if meta:
            return meta.get('content', '')
        return ""
