"""Capture genuine running Streamlit states with Playwright and installed Chrome."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.helpers import sha256_file

DESTINATION = ROOT / "reports" / "screenshots"
REQUIRED = [
    "01_main_interface.png",
    "02_high_confidence_answer.png",
    "03_typo_correction.png",
    "04_ambiguous_clarification.png",
    "05_unsupported_query_fallback.png",
    "06_live_kb_addition.png",
    "07_evaluation_dashboard.png",
]


def start_server(port: int, kb_path: Path | None = None) -> tuple[subprocess.Popen, object]:
    environment = os.environ.copy()
    environment.update({
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "NLTK_DATA": str(ROOT / ".nltk_data"), "PYTHONIOENCODING": "utf-8",
    })
    if kb_path:
        environment["CAMPUSSIQ_KB_PATH"] = str(kb_path)
    log_path = DESTINATION / f"streamlit_server_{port}.log"
    log_handle = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen(
        [
            sys.executable, "-m", "streamlit", "run", "app.py",
            "--server.port", str(port), "--server.headless", "true",
            "--browser.gatherUsageStats", "false",
        ],
        cwd=ROOT, env=environment, stdout=log_handle, stderr=subprocess.STDOUT,
    )
    deadline = time.time() + 90
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Streamlit exited early; inspect {log_path}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2) as response:
                if response.status == 200:
                    return process, log_handle
        except Exception:
            time.sleep(0.5)
    process.terminate()
    raise TimeoutError("Streamlit health endpoint did not become ready")


def stop_server(process: subprocess.Popen, log_handle: object) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
    log_handle.close()


def fresh_page(browser, port: int):
    context = browser.new_context(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
    page = context.new_page()
    page.set_default_timeout(120000)
    page.goto(f"http://127.0.0.1:{port}", wait_until="domcontentloaded", timeout=120000)
    page.get_by_text("Intelligent College Helpdesk Assistant", exact=True).wait_for(timeout=120000)
    return context, page


def capture(page, filename: str) -> dict:
    page.wait_for_timeout(1800)
    body_text = page.locator("body").inner_text()
    if "DeltaGenerator" in body_text or "Creator of Delta protobuf messages" in body_text:
        raise RuntimeError(f"Unintended Streamlit object documentation is visible before {filename}")
    path = DESTINATION / filename
    page.screenshot(path=str(path), full_page=True, animations="disabled")
    return {"file": filename, "sha256": sha256_file(path), "bytes": path.stat().st_size}


def send_query(page, query: str, expected_text: str) -> None:
    box = page.get_by_placeholder("Ask a question about your college...")
    box.fill(query)
    box.press("Enter")
    page.wait_for_function(
        "text => document.body.innerText.includes(text)", arg=expected_text, timeout=120000,
    )
    page.wait_for_timeout(1200)


def capture_standard_states(browser, port: int, captured: list[dict]) -> None:
    context, page = fresh_page(browser, port)
    captured.append(capture(page, "01_main_interface.png"))
    context.close()

    context, page = fresh_page(browser, port)
    page.get_by_role("button", name="Direct", exact=True).click()
    page.wait_for_function("document.body.innerText.includes('High Confidence')", timeout=120000)
    captured.append(capture(page, "02_high_confidence_answer.png"))
    context.close()

    context, page = fresh_page(browser, port)
    page.get_by_role("button", name="Spelling mistake", exact=True).click()
    page.wait_for_function("document.body.innerText.includes('Typo correction')", timeout=120000)
    captured.append(capture(page, "03_typo_correction.png"))
    context.close()

    context, page = fresh_page(browser, port)
    send_query(page, "What is the last date?", "Needs Clarification")
    page.wait_for_function("document.body.innerText.includes('Choose a related FAQ')", timeout=120000)
    page.wait_for_function(
        "Array.from(document.querySelectorAll('button')).some(button => button.innerText.includes('?') && button.innerText.includes(':'))",
        timeout=120000,
    )
    captured.append(capture(page, "04_ambiguous_clarification.png"))
    context.close()

    context, page = fresh_page(browser, port)
    page.get_by_role("button", name="Out of scope", exact=True).click()
    page.wait_for_function("document.body.innerText.includes('Unsupported Query')", timeout=120000)
    captured.append(capture(page, "05_unsupported_query_fallback.png"))
    context.close()

    context, page = fresh_page(browser, port)
    page.get_by_role("tab", name="Evaluation Dashboard", exact=True).click()
    page.get_by_text("Top-1 Accuracy", exact=True).wait_for(timeout=120000)
    page.wait_for_timeout(3000)
    captured.append(capture(page, "07_evaluation_dashboard.png"))
    context.close()


def capture_live_addition(browser, port: int, captured: list[dict]) -> None:
    context, page = fresh_page(browser, port)
    page.get_by_role("tab", name="Knowledge Base Manager", exact=True).click()
    page.get_by_label("Canonical question", exact=True).fill("How can an applicant request a demo campus preview?")
    page.get_by_label("Answer retrieved for students", exact=True).fill(
        "An applicant may request a fictional campus preview through the demo admissions events desk before accepting a seat."
    )
    page.get_by_label("Alternate question 1", exact=True).fill("Where do I arrange a guided preview of the demonstration campus?")
    page.get_by_label("Alternate question 2", exact=True).fill("Can prospective students request a campus orientation visit?")
    for label, value in (
        ("Keyword 1", "campus preview"), ("Keyword 2", "guided visit"),
        ("Keyword 3", "applicant orientation"), ("Keyword 4", "admissions events"),
    ):
        page.get_by_label(label, exact=True).fill(value)
    page.get_by_role("button", name="Validate and add FAQ", exact=True).click()
    page.wait_for_function("document.body.innerText.includes('Added ADM011')", timeout=120000)
    captured.append(capture(page, "06_live_kb_addition.png"))
    page.get_by_role("tab", name="Student Helpdesk", exact=True).click()
    send_query(page, "How can an applicant request a demo campus preview?", "ADM011")
    captured.append(capture(page, "06b_new_faq_retrieval.png"))
    context.close()


def write_manual_instructions(reason: str) -> None:
    text = """CampusIQ screenshot status
===========================
""" + reason + """

Required genuine screenshots:
1. Main interface: launch app.py and capture Student Helpdesk before querying.
2. High-confidence answer: click the Direct development/demo example.
3. Typo correction: click the Spelling mistake development/demo example.
4. Ambiguous clarification: submit the development query 'What is the last date?'.
5. Unsupported-query fallback: click the Out of scope development/demo example.
6. Live KB addition: add a valid FAQ in Knowledge Base Manager and capture the success state.
7. Evaluation Dashboard: select the dashboard tab after final evaluation artifacts exist.

Use full-page captures at 1440x1000 or larger. Never substitute mockups or edited images.
The demo video itself remains a manual user task.
"""
    (DESTINATION / "README.txt").write_text(text, encoding="utf-8")


def main() -> None:
    DESTINATION.mkdir(parents=True, exist_ok=True)
    captured: list[dict] = []
    status = "completed"
    error_message = None
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu"])
            process, log_handle = start_server(8765)
            try:
                capture_standard_states(browser, 8765, captured)
            finally:
                stop_server(process, log_handle)
            with tempfile.TemporaryDirectory(prefix="campusiq_screenshots_", dir=ROOT / "reports") as temporary:
                temp_path = Path(temporary)
                kb_path = temp_path / "knowledge_base.json"
                shutil.copy2(ROOT / "data" / "knowledge_base.json", kb_path)
                shutil.copy2(ROOT / "data" / "demo_policy.json", temp_path / "demo_policy.json")
                process, log_handle = start_server(8766, kb_path)
                try:
                    capture_live_addition(browser, 8766, captured)
                finally:
                    stop_server(process, log_handle)
            browser.close()
    except Exception as error:
        status = "blocked"
        error_message = f"{type(error).__name__}: {error}"
        write_manual_instructions("Automation was blocked; remaining captures are manual. " + error_message)
    else:
        (DESTINATION / "README.txt").write_text(
            "These are genuine Playwright captures of the running CampusIQ Streamlit application. "
            "The live addition used an isolated temporary KB copy; the evaluated KB was not modified. "
            "The demo video must still be recorded manually by the user.\n",
            encoding="utf-8",
        )
    manifest = {
        "status": status,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "method": "Playwright with installed Chrome and actual Streamlit server",
        "error": error_message,
        "required_files": REQUIRED,
        "captured": captured,
        "missing_required": [name for name in REQUIRED if not (DESTINATION / name).exists()],
    }
    (DESTINATION / "capture_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    if status != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
