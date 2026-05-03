from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.common.by import By
import time

options = Options()
# No headless — run as visible browser
options.add_argument("--disable-blink-features=AutomationControlled")
options.add_experimental_option("excludeSwitches", ["enable-automation"])
options.add_experimental_option("useAutomationExtension", False)
options.add_argument(
    "user-agent=Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

driver = webdriver.Chrome(options=options)
driver.execute_script(
    "Object.defineProperty(navigator, 'webdriver', {get: () => undefined})"
)

driver.get("http://howstat.com/cricket/Statistics/Players/PlayerProgressBat.asp?PlayerID=1735")

# Wait up to 30 seconds for Cloudflare to clear and the real page to load
try:
    WebDriverWait(driver, 30).until(
        EC.presence_of_element_located((By.CLASS_NAME, "TableLined"))
    )
    print("SUCCESS — page loaded")
    print("Title:", driver.title)
    print("Source preview:", driver.page_source[:500])
except Exception as e:
    print("FAILED — still on challenge page or timed out")
    print("Title:", driver.title)
    print(e)

driver.quit()