from urllib.parse import urlparse, urljoin
import hashlib
from typing import List

def normalize_url(url: str) -> str:
    """Normalize a given URL string."""
    if not url:
        return None
    url = url.split('#')[0]
    return url.strip()

def is_valid_url(url: str, allowed_domains: List[str]) -> bool:
    """
    STRICT CHECK: Only allow configured domains.
    BLOCK ALL SUBDOMAINS implicitly unless in allowed_domains.
    """
    if not url:
        return False
    try:
        parsed = urlparse(url)
        netloc = parsed.netloc.lower()
        
        # ABSOLUTE RESTRICTION
        if netloc not in allowed_domains:
            return False
        
        if parsed.scheme not in ['http', 'https']:
            return False
        
        return True
    except:
        return False

def generate_hash(content: str) -> str:
    """Generate MD5 hash of string content."""
    return hashlib.md5(content.encode('utf-8')).hexdigest()
