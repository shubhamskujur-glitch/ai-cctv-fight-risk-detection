"""Capture dashboard screenshots with Playwright (pip install playwright && playwright install chromium).

    python scripts/take_screenshots.py --url http://127.0.0.1:8000 --job <job_id>
"""
import argparse
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parent.parent / "docs" / "screenshots"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--job", default=None)
    ap.add_argument("--seek", type=float, default=None, help="seek the analysis video to this time (s)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=1)
        shots = [("overview", "#overview", 4), ("monitoring", "#monitor", 6), ("crowd_risk", "#crowd", 6),
                 ("alerts", "#alerts", 3), ("models", "#models", 4)]
        if a.job:
            shots.insert(1, ("footage_analysis", f"#upload/{a.job}", 6))
        for name, hash_, wait in shots:
            pg.goto(f"{a.url}/{hash_}")
            pg.wait_for_timeout(wait * 1000)
            if name == "alerts":
                items = pg.locator("div.cursor-pointer.border-b")
                if items.count():
                    items.first.click(); pg.wait_for_timeout(1500)
            if name == "footage_analysis" and a.seek is not None:
                pg.evaluate(f"(() => {{ const v = document.querySelector('video'); if (v) {{ v.currentTime = {a.seek}; }} }})()")
                pg.wait_for_timeout(2000)
            pg.screenshot(path=str(OUT / f"{name}.png"), full_page=True)
            print("saved", OUT / f"{name}.png")
        b.close()


if __name__ == "__main__":
    main()
