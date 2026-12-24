"""Run the app on every sample receipt and save the screenshots used in the README."""

import argparse
import time

from playwright.sync_api import sync_playwright

from vouch.config import Settings

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--url", default="http://127.0.0.1:8000")
args = parser.parse_args()
out = Settings().results_dir.parents[1] / "docs" / "screenshots"

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1440, "height": 960}, device_scale_factor=2)
    page.goto(args.url)
    samples = page.locator(".samples button")
    samples.first.wait_for()
    for i in range(samples.count()):
        samples.nth(i).click()
        page.locator(".history li").nth(i).wait_for()
    for text, name in (("receipt-2", "posted"), ("receipt-5", "review")):
        button = page.locator(".history button", has_text=text).last
        if button.count():
            button.click()
            page.locator(".record tr", has_text="Total").last.hover()
            time.sleep(0.5)
            page.screenshot(path=out / f"{name}.jpg", type="jpeg", quality=80)
    page.get_by_role("button", name="Risk policy").click()
    page.locator(".chart").first.wait_for()
    page.screenshot(path=out / "policy.png", full_page=True)
    page.set_viewport_size({"width": 390, "height": 844})
    page.get_by_role("button", name="Receipts").click()
    page.screenshot(path=out / "mobile.jpg", type="jpeg", quality=80)
    browser.close()
