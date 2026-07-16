import time
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.chrome.service import Service
from nrsc_crawler.utils.logger import setup_logger

logger = setup_logger(__name__)

class BrowserManager:
    """Manages the Selenium WebDriver instance."""
    
    def __init__(self, config: dict):
        self.config = config
        self.driver = None
        self.init_driver()
        
    def init_driver(self):
        """Initialize Chrome WebDriver"""
        try:
            chrome_options = webdriver.ChromeOptions()
            chrome_options.add_argument('--start-maximized')
            chrome_options.add_argument('--disable-notifications')
            chrome_options.add_argument('--disable-popup-blocking')
            chrome_options.add_argument('--disable-blink-features=AutomationControlled')
            chrome_options.add_argument('--no-sandbox')
            chrome_options.add_argument('--disable-dev-shm-usage')
            chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
            chrome_options.add_experimental_option('useAutomationExtension', False)
            
            if self.config.get("headless", False):
                chrome_options.add_argument('--headless')
            
            try:
                service = Service(ChromeDriverManager().install())
                self.driver = webdriver.Chrome(service=service, options=chrome_options)
            except Exception as e:
                logger.warning(f"WebDriver Manager failed: {e}. Trying direct Chrome...")
                self.driver = webdriver.Chrome(options=chrome_options)
            
            self.driver.set_page_load_timeout(30)
            logger.info("Selenium WebDriver initialized")
        except Exception as e:
            logger.error(f"Error initializing WebDriver: {e}")
            raise
    
    def fetch_page(self, url: str) -> str:
        """Fetch page using Selenium with JavaScript rendering and scrolling"""
        try:
            logger.info(f"Fetching: {url}")
            timeout = self.config.get("page_load_timeout", 60)
            self.driver.set_page_load_timeout(timeout)
            
            self.driver.get(url)
            time.sleep(1)  # Initial wait
            
            # Wait for body element
            WebDriverWait(self.driver, 30).until(
                EC.presence_of_element_located((By.TAG_NAME, "body"))
            )
            
            # Scroll page
            logger.debug("Scrolling page to load dynamic content...")
            scroll_pause_time = self.config.get("scroll_pause_time", 0.3)
            screen_height = self.driver.execute_script("return window.innerHeight")
            
            for i in range(3):
                self.driver.execute_script(f"window.scrollBy(0, {screen_height});")
                time.sleep(scroll_pause_time)
            
            # Scroll back to top
            self.driver.execute_script("window.scrollTo(0, 0);")
            time.sleep(0.5)
            
            # Click buttons that might expand content
            try:
                buttons = self.driver.find_elements(By.CSS_SELECTOR, "button[aria-expanded='false'], [role='button'][aria-expanded='false']")
                for button in buttons[:5]:
                    try:
                        self.driver.execute_script("arguments[0].click();", button)
                        time.sleep(0.2)
                    except:
                        pass
            except:
                pass
            
            time.sleep(1)
            return self.driver.page_source
        
        except Exception as e:
            logger.error(f"Error fetching {url}: {e}")
            return None
            
    def close(self):
        """Close WebDriver"""
        if self.driver:
            self.driver.quit()
            logger.info("Selenium driver closed")
