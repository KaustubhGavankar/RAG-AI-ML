import sys
import os

# Ensure the root project directory is in the sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from nrsc_crawler.utils.config import load_config
from nrsc_crawler.engine.crawler import RestrictedNRSCCrawler

def main():
    print("Loading configuration...")
    config = load_config()
    
    crawler = RestrictedNRSCCrawler(config)
    try:
        crawler.run()
    except KeyboardInterrupt:
        print("\nCrawl interrupted by user.")
    finally:
        crawler.close()

if __name__ == "__main__":
    main()
