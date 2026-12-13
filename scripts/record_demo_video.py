"""Record a genuine 3-5 minute demonstration video of the running CampusIQ app.

Uses Playwright with installed Chrome against a real headless Streamlit server.
The Knowledge Base Manager demo runs against an isolated temporary KB copy via
CAMPUSSIQ_KB_PATH (supported by app.current_kb_path); the frozen KB is never modified.
Only development/demo queries (DEV-D01, DEV-T01, DEV-P02, DEV-A05, DEV-O01) are shown.

Usage:
    .\\.venv\\Scripts\\python.exe scripts\\record_demo_video.py
Output: reports/demo_video.mp4 (H.264 + mov_text caption track; no audio narration).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PORT = 8770
URL = f"http://127.0.0.1:{PORT}"
OUTPUT = ROOT / "reports" / "demo_video.mp4"
VIEWPORT = {"width": 1440, "height": 1000}

SEGMENTS = [
    ("intro", 25), ("architecture", 25), ("direct", 25), ("typo", 25),
    ("paraphrase", 20), ("ambiguous", 30), ("oos", 20), ("kb_manager", 45),
    ("dashboard", 35), ("closing", 20),
]

CAPTIONS = [
    (0, 25, "CampusIQ: a retrieval-only, confidence-aware college helpdesk. Answers come verbatim from a validated fictional JSON knowledge base - no LLM at runtime."),
    (25, 50, "Architecture: preprocessing and typo correction, then hybrid retrieval (384-d MiniLM embeddings 0.75 + word TF-IDF 0.15 + char TF-IDF 0.10), then calibrated ANSWER / CLARIFY / REJECT gates. One backend serves UI, CLI, tests, and evaluation."),
    (50, 75, "Normal FAQ query (DEV-D01): a direct question retrieves ADM008 and answers with High Confidence."),
    (75, 100, "Typo query (DEV-T01): 'appliction' is corrected to 'application' by the dictionary-guarded Damerau-Levenshtein corrector, then answered."),
    (100, 120, "Heavy paraphrase (DEV-P02): semantic embeddings match the lateral-entry FAQ despite few shared words."),
    (120, 150, "Ambiguous query (DEV-A05, 'Who is eligible?'): competing categories trigger CLARIFY with category suggestion buttons instead of guessing."),
    (150, 170, "Out-of-scope query (DEV-O01): the exemplar-based OOS guard and reject threshold produce REJECT - unsupported requests are never answered."),
    (170, 215, "Knowledge Base Manager: a new fictional FAQ is validated, written atomically with a backup and SHA-256, and becomes retrievable immediately. This uses an isolated scratch KB copy; the frozen KB is untouched."),
    (215, 250, "Evaluation Dashboard: frozen final-test metrics, figures, ablations, and error analysis generated from executed runs."),
    (250, 270, "Closing: 117/117 tests pass, the final test was frozen and run once, and every displayed number comes from hash-verified artifacts. All data is fictional CampusIQ Demo College data."),
]


def start_server(kb_path: Path) -> subprocess.Popen:
    environment = os.environ.copy()
    environment.update({
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "NLTK_DATA": str(ROOT / ".nltk_data"), "PYTHONIOENCODING": "utf-8",
        "CAMPUSSIQ_KB_PATH": str(kb_path),
    })
    process = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app.py",
         "--server.port", str(PORT), "--server.headless", "true",
         "--browser.gatherUsageStats", "false"],
        cwd=ROOT, env=environment,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    deadline = time.time() + 120
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError("Streamlit exited early")
        try:
            with urllib.request.urlopen(f"{URL}/_stcore/health", timeout=2) as response:
                if response.status == 200:
                    return process
        except Exception:
            time.sleep(0.5)
    process.terminate()
    raise TimeoutError("Streamlit health endpoint not ready")


def wait_ready(page) -> None:
    page.goto(URL, wait_until="domcontentloaded", timeout=120000)
    page.get_by_text("Intelligent College Helpdesk Assistant", exact=True).wait_for(timeout=180000)
    page.wait_for_timeout(2000)


def hold(page, seconds: float) -> None:
    page.wait_for_timeout(int(seconds * 1000))


def send_query(page, query: str, expected: str) -> None:
    box = page.get_by_placeholder("Ask a question about your college...")
    box.click()
    box.fill(query)
    box.press("Enter")
    page.wait_for_function(
        "text => document.body.innerText.includes(text)", arg=expected, timeout=120000,
    )
    page.wait_for_timeout(1500)


def run_segments(page) -> None:
    t0 = time.time()

    hold(page, 25)  # 1. intro / problem statement

    hold(page, 25)  # 2. architecture overview (sidebar visible: model, thresholds)

    page.get_by_role("button", name="Direct", exact=True).click()  # 3. DEV-D01
    page.wait_for_function("document.body.innerText.includes('High Confidence')", timeout=120000)
    hold(page, 23)

    page.get_by_role("button", name="Spelling mistake", exact=True).click()  # 4. DEV-T01
    page.wait_for_function("document.body.innerText.includes('Typo correction')", timeout=120000)
    hold(page, 23)

    page.get_by_role("button", name="Heavy paraphrase", exact=True).click()  # 5. DEV-P02
    page.wait_for_function("document.body.innerText.includes('High Confidence')", timeout=120000)
    hold(page, 18)

    send_query(page, "Who is eligible?", "Needs Clarification")  # 6. DEV-A05
    page.wait_for_function(
        "Array.from(document.querySelectorAll('button')).some(b => b.innerText.includes('?') && b.innerText.includes(':'))",
        timeout=120000,
    )
    hold(page, 28)

    page.get_by_role("button", name="Out of scope", exact=True).click()  # 7. DEV-O01
    page.wait_for_function("document.body.innerText.includes('Unsupported Query')", timeout=120000)
    hold(page, 18)

    page.get_by_role("tab", name="Knowledge Base Manager", exact=True).click()  # 8. KB manager (scratch KB)
    page.get_by_label("Canonical question", exact=True).fill(
        "How can an applicant request a demo campus preview?")
    page.get_by_label("Answer retrieved for students", exact=True).fill(
        "An applicant may request a fictional campus preview through the demo admissions events desk before accepting a seat.")
    page.get_by_label("Alternate question 1", exact=True).fill(
        "Where do I arrange a guided preview of the demonstration campus?")
    page.get_by_label("Alternate question 2", exact=True).fill(
        "Can prospective students request a campus orientation visit?")
    for label, value in (("Keyword 1", "campus preview"), ("Keyword 2", "guided visit"),
                         ("Keyword 3", "applicant orientation"), ("Keyword 4", "admissions events")):
        page.get_by_label(label, exact=True).fill(value)
    page.get_by_role("button", name="Validate and add FAQ", exact=True).click()
    page.wait_for_function("document.body.innerText.includes('Added ADM011')", timeout=120000)
    hold(page, 12)
    page.get_by_role("tab", name="Student Helpdesk", exact=True).click()
    send_query(page, "How can an applicant request a demo campus preview?", "ADM011")
    hold(page, 16)

    page.get_by_role("tab", name="Evaluation Dashboard", exact=True).click()  # 9. dashboard
    page.get_by_text("Top-1 Accuracy", exact=True).wait_for(timeout=120000)
    hold(page, 33)

    page.get_by_role("tab", name="Student Helpdesk", exact=True).click()  # 10. closing
    hold(page, 20)
    print(f"segments wall time: {time.time() - t0:.1f}s", flush=True)


def write_srt(path: Path) -> None:
    def fmt(seconds: float) -> str:
        millis = int(round(seconds * 1000))
        h, millis = divmod(millis, 3600000)
        m, millis = divmod(millis, 60000)
        s, millis = divmod(millis, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{millis:03d}"

    lines = []
    for index, (start, end, text) in enumerate(CAPTIONS, 1):
        lines.append(f"{index}\n{fmt(start)} --> {fmt(end)}\n{text}\n")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    from playwright.sync_api import sync_playwright

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="campusiq_video_") as temp:
        temp_path = Path(temp)
        kb_path = temp_path / "knowledge_base.json"
        shutil.copy2(ROOT / "data" / "knowledge_base.json", kb_path)
        shutil.copy2(ROOT / "data" / "demo_policy.json", temp_path / "demo_policy.json")

        process = start_server(kb_path)
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(
                    channel="chrome", headless=True, args=["--disable-gpu"])
                warm = browser.new_context(viewport=VIEWPORT)
                warm_page = warm.new_page()
                wait_ready(warm_page)  # server-side model/index warm-up
                warm.close()

                video_dir = temp_path / "video"
                context = browser.new_context(
                    viewport=VIEWPORT, device_scale_factor=1,
                    record_video_dir=str(video_dir), record_video_size=VIEWPORT,
                )
                page = context.new_page()
                page.set_default_timeout(120000)
                wait_ready(page)
                run_segments(page)
                context.close()  # finalizes the .webm
                browser.close()
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()

        webm = next(video_dir.glob("*.webm"))
        srt = temp_path / "captions.srt"
        write_srt(srt)
        raw = temp_path / "raw.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(webm), "-c:v", "libx264", "-preset", "medium",
             "-crf", "23", "-pix_fmt", "yuv420p", "-r", "30", "-an", str(raw)],
            check=True, capture_output=True, text=True,
        )
        probe = json.loads(subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(raw)],
            check=True, capture_output=True, text=True).stdout)
        duration = float(probe["format"]["duration"])
        print(f"raw duration: {duration:.1f}s", flush=True)
        start = 0.0
        if duration > 300:
            start = duration - 298
        elif duration < 180:
            raise SystemExit(f"Recording too short: {duration:.1f}s; re-record with longer holds")
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{start:.2f}", "-i", str(raw),
             "-i", str(srt), "-map", "0:v", "-map", "1:0",
             "-c:v", "copy", "-c:s", "mov_text", "-movflags", "+faststart",
             str(OUTPUT)],
            check=True, capture_output=True, text=True,
        )
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams",
         str(OUTPUT)], check=True, capture_output=True, text=True).stdout)
    video = next(s for s in probe["streams"] if s["codec_type"] == "video")
    audio = [s for s in probe["streams"] if s["codec_type"] == "audio"]
    print(json.dumps({
        "output": str(OUTPUT.relative_to(ROOT)),
        "duration_seconds": float(probe["format"]["duration"]),
        "size_bytes": OUTPUT.stat().st_size,
        "resolution": f"{video['width']}x{video['height']}",
        "frame_rate": video["avg_frame_rate"],
        "video_codec": video["codec_name"],
        "audio_streams": len(audio),
        "subtitle_streams": len([s for s in probe["streams"] if s["codec_type"] == "subtitle"]),
    }, indent=2))


if __name__ == "__main__":
    main()
