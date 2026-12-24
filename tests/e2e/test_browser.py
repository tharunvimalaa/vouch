"""Drives the real app: OCR, model, certificate and UI. Needs artifacts/model and web/dist."""

import os
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(
        not (ROOT / "artifacts/model/policy.json").exists() or not (ROOT / "web/dist").exists(),
        reason="needs a trained model and a built UI",
    ),
]
PORT = 8765


@pytest.fixture(scope="module")
def server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    env = {**os.environ, "VOUCH_STORE_DIR": str(tmp_path_factory.mktemp("store"))}
    command = [sys.executable, "-m", "vouch.cli", "serve", "--port", str(PORT)]
    process = subprocess.Popen(command, cwd=ROOT, env=env)
    url = f"http://127.0.0.1:{PORT}"
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f"{url}/api/health", timeout=1)
                break
            except OSError:
                time.sleep(0.5)
        else:
            pytest.fail("server did not start")
        yield url
    finally:
        process.terminate()
        process.wait(10)


def test_read_review_and_policy(server: str) -> None:
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.goto(server)

        # Read every sample; the set is chosen to contain at least one that needs review.
        samples = page.locator(".samples button")
        expect(samples).to_have_count(len(list((ROOT / "samples").glob("*.jpg"))))
        for i in range(samples.count()):
            samples.nth(i).click()
            expect(page.locator(".history li")).to_have_count(i + 1, timeout=30_000)
        expect(page.locator(".receipt .field").first).to_be_attached()

        # The demo admits its own mistakes: sample 4 is posted with a wrong tax amount.
        page.locator(".history button", has_text="receipt-4").click()
        expect(page.locator(".known")).to_contain_text("posted with a mistake")

        page.locator(".history button", has_text="Needs review").first.click()
        page.get_by_label("Total", exact=True).fill("abc")
        page.get_by_role("button", name="Confirm amounts").click()
        expect(page.get_by_role("alert")).to_contain_text("not a number")
        page.get_by_label("Total", exact=True).fill("12,500")
        page.get_by_role("button", name="Confirm amounts").click()
        expect(page.get_by_role("heading", name="Reviewed")).to_be_visible()
        expect(page.locator(".record tr", has_text="Total").last).to_contain_text("12,500")
        expect(page.locator(".outcome")).to_contain_text("Total corrected from")
        expect(page.locator(".tally")).to_contain_text("1 reviewed (1 corrected)")
        page.get_by_role("button", name="Next to review").click()
        expect(page.get_by_role("heading", name="Needs review")).to_be_visible()

        page.get_by_role("button", name="Risk policy").click()
        expect(page.locator(".squares i.posted").first).to_be_visible()
        expect(page.get_by_text("Experimental")).to_have_count(0)
        page.get_by_label("Acceptable error").fill("0.05")
        expect(page.get_by_text("Experimental")).to_be_visible()
        page.get_by_label("Acceptable error").fill("0.01")
        expect(page.locator(".squares i.posted")).to_have_count(0)
        expect(page.get_by_text("everything would go to review")).to_be_visible()
        assert errors == []
        browser.close()
