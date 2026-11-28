"""Capture a screenshot of every dashboard view (needs `streamlit run app/Home.py --server.port 8599` running).
Run: python notebooks/screenshots.py"""
from pathlib import Path

from playwright.sync_api import sync_playwright

PAGES = ["overview", "insights", "data-health", "explorer", "anomalies", "stockouts", "macro", "accuracy",
         "explainer", "lifecycle", "procurement", "exceptions", "download"]
OUT = Path(__file__).resolve().parents[1] / "docs" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)

with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1600, "height": 1000})
    for name in PAGES:
        pg.goto(f"http://localhost:8599/{'' if name == 'overview' else name}", wait_until="networkidle")
        pg.wait_for_timeout(6000)
        pg.screenshot(path=str(OUT / f"{name}.png"), full_page=True)
        print("saved", name)
    b.close()
