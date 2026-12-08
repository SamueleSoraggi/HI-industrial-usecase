"""Headless check of the interactive page: no JS errors, every what-if answer renders,
and moving the controls changes the answers.

Run after `quarto render report.qmd`:  python test_page.py [libs_dir]
libs_dir (optional): a node_modules folder with d3, @observablehq/plot, @observablehq/inputs
and htl, served in place of the jsdelivr CDN (for offline machines).
"""
import functools
import http.server
import json
import re
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).parent
LIBS = Path(sys.argv[1]) if len(sys.argv) > 1 else None
N = 5  # answer boxes: tool-life demo + four what-if questions


def serve():
    h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT))
    h.log_message = lambda *a, **k: None
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv.server_address[1]


def cdn(route):
    m = re.match(r"https://cdn\.jsdelivr\.net/npm/((?:@[^/]+/)?[^@/]+)(?:@[^/]*)?(/.*)?$", route.request.url)
    pkg, path = m.group(1), (m.group(2) or "").lstrip("/")
    base = LIBS / pkg
    meta = json.loads((base / "package.json").read_text()) if (base / "package.json").exists() else {}
    main_file = meta.get("jsdelivr") or meta.get("unpkg") or meta.get("main") or "index.js"
    f = base / (path if path and path != "+esm" else main_file)
    if not f.exists() and path.endswith(".js"):
        f = base / main_file
    if not f.exists():
        print("missing from local libs:", route.request.url)
        return route.abort()
    ctype = "application/json" if f.suffix == ".json" else "application/javascript"
    route.fulfill(status=200, body=f.read_bytes(), headers={"content-type": ctype, "access-control-allow-origin": "*"})


def answers(page):
    return [t.strip() for t in page.locator(".qa").all_inner_texts()]


def slide(page, label, value):
    r = page.locator("form", has_text=label).locator("input[type=range]")
    r.fill(str(value))
    r.dispatch_event("input")


def main():
    port = serve()
    errors = []
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": 1200, "height": 900})
        if LIBS:
            page.route("https://cdn.jsdelivr.net/npm/**", cdn)
            page.route("https://cdnjs.cloudflare.com/polyfill/**", lambda r: r.fulfill(status=200, body="", headers={"content-type": "application/javascript"}))
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: m.type == "error" and errors.append(m.text))
        page.goto(f"http://127.0.0.1:{port}/report.html")
        try:
            page.wait_for_function(f"document.querySelectorAll('.qa').length >= {N}", timeout=90000)
        except Exception:
            print("page did not finish:", page.locator(".observablehq--error").all_inner_texts()[:5], errors[:8])
            raise
        page.wait_for_timeout(3000)
        a0 = answers(page)
        assert len(a0) == N and all(len(a) > 80 for a in a0), a0
        assert not page.locator(".observablehq--error").count(), page.locator(".observablehq--error").all_inner_texts()
        assert page.locator("table.limits").count() == 2
        page.screenshot(path="/tmp/page_default.png", full_page=True)

        # yellow bar: a dearer failure changes the cost answers (Q1, Q2)
        slide(page, "Unplanned failure", 3000)
        page.wait_for_timeout(2000)
        a1 = answers(page)
        assert a1[1] != a0[1] and "€" in a1[1], a1[1]

        # each question's own controls
        slide(page, "Tool lives seen", 120)
        slide(page, "Change tool after", 220)
        slide(page, "Spindle speed", 10)
        slide(page, "Torque / depth", 10)
        slide(page, "Torque of the job", 70)
        slide(page, "Operations flagged", 10)
        page.wait_for_timeout(4000)
        a2 = answers(page)
        assert "After 120 tool lives" in a2[0], a2[0]
        assert "Changing at 220 min" in a2[1], a2[1]
        assert "power" in a2[2].lower() and "+" in a2[2], a2[2]
        assert "70 Nm" in a2[3], a2[3]
        assert "Flagging 10%" in a2[4], a2[4]
        page.screenshot(path="/tmp/page_changed.png", full_page=True)
        b.close()
    assert not errors, errors
    print("page ok:", N, "answers, controls update them, no errors")
    for a in a2:
        print("-", a[:260].replace("\n", " "))


if __name__ == "__main__":
    main()
