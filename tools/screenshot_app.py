"""Screenshot a running Streamlit app with Playwright using the locally installed Chrome.
Usage: python tools/screenshot_app.py <url> <out.png> [wait_text]"""
import sys
from playwright.sync_api import sync_playwright
url, out = sys.argv[1], sys.argv[2]
wait_text = sys.argv[3] if len(sys.argv) > 3 else None
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True)
    page = b.new_page(viewport={"width": 1400, "height": 1700})
    page.goto(url)
    if wait_text:
        page.get_by_text(wait_text).first.wait_for(timeout=60000)
    page.wait_for_timeout(3000)
    page.screenshot(path=out, full_page=True)
    b.close()
print("saved", out)
