"""Open the hosted dashboard in a browser, wake it if needed, and verify that its data has loaded.

A real browser visit counts as traffic, so regular runs stop Community Cloud from
putting the app to sleep. The result says whether the app was already awake.
"""

import os

import json
from pathlib import Path
import re
import time
from urllib.parse import urlsplit

from playwright.sync_api import Error, sync_playwright


URL = "https://exoexplorer.streamlit.app/"


def describe_page(page):
    """Expose useful cloud diagnostics without cookies or URL query strings."""
    details = []
    for frame in page.frames:
        try:
            details.append({
                "host": urlsplit(frame.url).hostname,
                "text": frame.locator("body").inner_text(timeout=3000)[:2500],
            })
        except Error:
            continue
    return json.dumps(details, ensure_ascii=False)


def visit(page, timeout=300):
    """Return (planet count, whether the wake-up button had to be clicked)."""
    page.goto(URL, wait_until="domcontentloaded", timeout=60000)
    woke = False
    deadline = time.monotonic() + timeout
    last_wake = last_retry = 0.0
    while time.monotonic() < deadline:
        # Community Cloud can wrap the app in an iframe. Locators on page alone
        # never reach the catalogue or a wake-up control inside a child frame.
        for frame in page.frames:
            try:
                count = frame.get_by_test_id("catalogue-count")
                if count.count() and count.first.is_visible():
                    value = count.first.inner_text(timeout=3000).split()[0]
                    if int(value.replace(",", "")) > 0:
                        print(f"Dashboard ready: {value} planets loaded.", flush=True)
                        return value, woke
                wake = frame.get_by_role(
                    "button", name=re.compile(r"yes, get this app back up|wake.*app", re.I)
                )
                if wake.count() and wake.first.is_visible() and time.monotonic() - last_wake > 30:
                    wake.first.click(timeout=10000)
                    last_wake = time.monotonic()
                    woke = True
                    print("Clicked Streamlit's wake-up button.", flush=True)
                retry = frame.get_by_role("button", name="Try again", exact=True)
                if retry.count() and retry.first.is_visible() and time.monotonic() - last_retry > 60:
                    retry.first.click(timeout=10000)
                    last_retry = time.monotonic()
                    print("Retrying the app's data load.", flush=True)
            except (Error, ValueError):
                # Waking the app replaces frames and navigates the page.
                continue
        page.wait_for_timeout(1000)
    raise RuntimeError("Dashboard did not load its planet data. " + describe_page(page))


if __name__ == "__main__":
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page()
        Path("visit-results").mkdir(exist_ok=True)
        try:
            for attempt in range(1, 4):
                try:
                    count, woke = visit(page)
                    status = (
                        "was asleep - clicked the wake-up button, now awake"
                        if woke else "already awake"
                    )
                    message = f"ExoExplorer {status} ({count} planets loaded)."
                    print("::notice::" + message, flush=True)
                    summary = os.environ.get("GITHUB_STEP_SUMMARY")
                    if summary:
                        with open(summary, "a", encoding="utf-8") as handle:
                            handle.write(message + "\n")
                    break
                except (Error, RuntimeError) as error:
                    message = str(error)
                    print(f"Attempt {attempt} failed: {message}", flush=True)
                    page.screenshot(path=f"visit-results/attempt-{attempt}.png", full_page=True)
                    if attempt == 3:
                        # Check annotations remain readable through GitHub's API
                        # even when downloading the log archive is unavailable.
                        annotation = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
                        print("::error::" + annotation, flush=True)
                        raise
                    page.wait_for_timeout(15000)
        finally:
            browser.close()
