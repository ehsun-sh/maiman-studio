"""Drive the studio's results dock in a real browser, against a live session server.

The companion of ``tools/check_studio_inspector.py`` for the results phase: runs
kept in History and told apart, a pinned run drawn under the live one with the
change beside each figure, Diff and Restore, plots and data leaving as SVG, PNG,
CSV and Python, the dock resized and maximised, a marker on a sample, the eye's
cursors and the engine's eye opening, the theory curve, a two-axis sweep, and a
goal seek whose answer can be undone. ``tests/test_studio.py`` checks the page
from its text; these are the claims that need a pointer and an engine.

    pip install playwright
    python tools/check_studio_results.py [--browser /path/to/chromium]

It starts the session server itself, on a free loopback port. Every check
prints one line; the exit status is the number that failed.
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

FAILED: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILED.append(name)


def run(page: Any) -> None:
    """Press Run and wait for the engine's answer."""
    page.click("#run-btn")
    # A quick run can finish before the first poll sees the button disabled.
    with contextlib.suppress(Exception):
        page.wait_for_function("() => document.querySelector('#run-btn').disabled", timeout=5000)
    page.wait_for_function("() => !document.querySelector('#run-btn').disabled", timeout=120000)
    page.wait_for_timeout(250)


def open_example(page: Any, group: str, key: str) -> None:
    page.click("#examples-btn")
    page.hover(f"text={group}")
    page.click(f"#example-{key}")
    page.wait_for_timeout(600)
    if page.is_visible("#lesson-close"):
        page.click("#lesson-close")


def pick(page: Any, label: str) -> None:
    page.locator(f'[data-node="{label}"] .node-box').click()
    page.wait_for_timeout(80)


def field(page: Any, name: str) -> Any:
    return page.locator(f'.field[data-param="{name}"] input')


def download(page: Any, pane: str, row: str) -> tuple[str, bytes]:
    page.click(f'.export-btn[data-export="{pane}"]')
    with page.expect_download() as info:
        page.click(f"#{row}")
    item = info.value
    path = item.path()
    return item.suggested_filename, Path(path).read_bytes() if path else b""


def history_checks(page: Any) -> None:
    open_example(page, "3 · Amplified and WDM links", "wdm-osa")
    run(page)
    page.click('.tab[data-pane="hist"]')
    page.locator(".hist-row").first.locator('button[data-act="pin"]').click()
    pick(page, "edfa1")
    gain = field(page, "gain")
    before = gain.input_value()
    gain.fill(str(float(before) - 2))
    gain.press("Enter")
    run(page)
    rows = page.locator(".hist-row").count()
    check("every run is kept in History", rows == 2, str(rows))
    labels = page.eval_on_selector_all(".hist-label", "els => els.map(e => e.textContent)")
    check(
        "and each is named for its run",
        labels[:1] == ["run 2 · " + labels[0].split(" · ")[1]],
        ", ".join(labels),
    )
    strip = page.text_content("#metric-strip") or ""
    check(
        "the strip shows the change against the pinned run",
        "(" in strip and "\u2212" in strip,
        strip,
    )
    page.click('.tab[data-pane="osa"]')
    page.wait_for_timeout(250)
    bar = page.text_content("#traces-osa") or ""
    check("the pinned spectrum is listed under the live one", "pinned · osa" in bar, bar)

    page.click('.tab[data-pane="hist"]')
    page.locator(".hist-row").nth(1).locator('button[data-act="diff"]').click()
    page.wait_for_timeout(150)
    diff = page.text_content("#help-dialog-body") or ""
    check("Diff names the parameter that changed", "edfa1.gain:" in diff, diff.strip()[:80])
    page.keyboard.press("Escape")

    page.locator(".hist-row").nth(1).locator('button[data-act="restore"]').click()
    page.wait_for_timeout(250)
    badge = page.text_content("#provenance") or ""
    check("Restore says the numbers are from History", badge == "history — run 1", badge)
    pick(page, "edfa1")
    check("and puts the run's parameters back", field(page, "gain").input_value() == before)
    page.locator("#graph").focus()
    page.keyboard.press("Control+z")
    page.wait_for_timeout(120)
    pick(page, "edfa1")
    check("one undo takes the restore back", field(page, "gain").input_value() != before)


def export_checks(page: Any) -> None:
    page.click('.tab[data-pane="osa"]')
    page.wait_for_timeout(200)
    page.evaluate("() => document.getElementById('view-ground-dark').click()")
    name, body = download(page, "osa", "export-svg")
    text = body.decode("utf-8", "replace")
    check(
        "a spectrum leaves as SVG, named for what it is", name.startswith("wdm_osa-osa-osa-"), name
    )
    check("the SVG says which engine drew it", "<desc>" in text and "maiman 0." in text)
    check("and is on paper though the screen is graphite", 'fill="#ffffff"' in text[:2000])
    page.evaluate("() => document.getElementById('view-ground-light').click()")
    name, body = download(page, "osa", "export-png")
    check("and as a PNG", name.endswith(".png") and body[:4] == b"\x89PNG", name)
    name, body = download(page, "osa", "export-csv")
    head = body.decode("utf-8").splitlines()[0]
    check("its CSV header names the units", "power_dbm_per_12.5GHz" in head, head)
    name, body = download(page, "osa", "export-json")
    check("its JSON is the engine's payload", b'"power_per_resolution_w"' in body, name)

    page.click("#file-btn")
    page.click("#file-export-python")
    page.wait_for_selector("#py-source", timeout=20000)
    source = page.text_content("#py-source") or ""
    check("File → Export as Python shows a runnable script", "link.run()" in source)
    page.keyboard.press("Escape")


def dock_checks(page: Any) -> None:
    grip = page.locator("#dock-grip").bounding_box()
    height = page.locator("#dock").bounding_box()["height"]
    page.mouse.move(grip["x"] + 400, grip["y"] + 3)
    page.mouse.down()
    page.mouse.move(grip["x"] + 400, grip["y"] - 120, steps=6)
    page.mouse.up()
    page.wait_for_timeout(150)
    taller = page.locator("#dock").bounding_box()["height"]
    check("the grip makes the dock taller", taller > height + 100, f"{height} → {taller}")
    kept = page.evaluate("() => sessionStorage.getItem('maiman-dock')")
    check("and the height is kept for the tab", kept == str(round(taller)), str(kept))
    page.locator("#graph").focus()
    page.keyboard.press("Control+Shift+M")
    page.wait_for_timeout(150)
    check("ctrl+shift+M maximises the results", not page.is_visible("#graph"))
    page.keyboard.press("Escape")
    page.wait_for_timeout(150)
    check("Escape puts the canvas back", page.is_visible("#graph"))


def readout_checks(page: Any) -> None:
    page.click('.tab[data-pane="osa"]')
    page.wait_for_timeout(200)
    box = page.locator("#osa-canvas").bounding_box()
    page.mouse.click(box["x"] + box["width"] * 0.45, box["y"] + box["height"] * 0.5)
    page.wait_for_timeout(100)
    first = page.text_content("#markers-osa") or ""
    check("a click drops a marker on a sample", "M1" in first and "nm" in first, first[:60])
    page.keyboard.press("ArrowRight")
    page.wait_for_timeout(100)
    moved = page.text_content("#markers-osa") or ""
    check("→ moves it one sample", moved != first, moved[:60])


def eye_checks(page: Any) -> None:
    open_example(page, "2 · Direct-detection links", "ook-eye")
    run(page)
    page.click('.tab[data-pane="eye"]')
    page.wait_for_timeout(250)
    height = page.text_content("#e-height") or ""
    width = page.text_content("#e-width") or ""
    check("the eye's height is the engine's", "µA" in height, height)
    check("and so is its width", "UI" in width and "ps" in width, width)
    check("the cursors measure a symbol", (page.text_content("#e-dt") or "").endswith("ps"))

    page.click('.tab[data-pane="sens"]')
    page.select_option("#sw-node", "tx")
    page.select_option("#sw-param", "power")
    page.fill("#sw-from", "-24")
    page.fill("#sw-to", "-14")
    page.fill("#sw-steps", "6")
    page.click("#sw-run")
    page.wait_for_function(
        "() => document.querySelector('#sw-run').textContent === 'Run sweep'", timeout=120000
    )
    page.select_option("#sw-metric", "ber.out.ber_counted")
    page.wait_for_timeout(100)
    check("a BER curve offers the theory", page.is_visible("#sw-theory"))
    with page.expect_response("**/api/theory") as answer:
        page.check("#sw-theory")
    check("which is asked of the engine", answer.value.ok)

    page.click("#sw-axis2-add")
    page.select_option("#sw-node2", "fib")
    page.select_option("#sw-param2", "length")
    page.fill("#sw-from2", "0")
    page.fill("#sw-to2", "60")
    page.fill("#sw-steps", "4")
    page.fill("#sw-steps2", "3")
    page.click("#sw-run")
    page.wait_for_function(
        "() => document.querySelector('#sw-run').textContent === 'Run sweep'", timeout=180000
    )
    summary = page.text_content("#s-summary") or ""
    check("a second axis makes a surface", "4 \u00d7 3" in summary, summary)
    head = page.eval_on_selector_all("#sw-table th", "els => els.map(e => e.textContent)")
    check("tabulated as a grid", len(head) == 4 and "\\" in head[0], ", ".join(head))

    pick(page, "tx")
    power = field(page, "power").input_value()
    page.click("#sim-btn")
    page.click("#sim-goal-seek")
    page.select_option("#gs-node", "tx")
    page.select_option("#gs-param", "power")
    page.fill("#gs-low", "-25")
    page.fill("#gs-high", "-10")
    page.fill("#gs-metric", "ber.out.q_db")
    page.select_option("#gs-goal", "reach")
    page.fill("#gs-target", "15.6")
    page.click("#gs-run")
    page.wait_for_function("() => !document.querySelector('#help-dialog').open", timeout=180000)
    pick(page, "tx")
    found = field(page, "power").input_value()
    check("goal seek applies the value it found", found != power, f"{power} → {found}")
    page.locator("#graph").focus()
    page.keyboard.press("Control+z")
    page.wait_for_timeout(100)
    pick(page, "tx")
    check("and one undo takes it back", field(page, "power").input_value() == power)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--browser", help="a Chromium executable, if Playwright has none")
    args = parser.parse_args()

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("needs Playwright: pip install playwright", file=sys.stderr)
        return 2
    from maiman.server import serve

    httpd = serve("127.0.0.1", 0)
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    launch: Callable[..., Any]
    try:
        with sync_playwright() as playwright:
            launch = playwright.chromium.launch
            browser = launch(executable_path=args.browser) if args.browser else launch()
            page = browser.new_page(viewport={"width": 1440, "height": 900}, accept_downloads=True)
            # The checks start on the flagship, as a return visit does; a first
            # visit opens the Welcome panel over an empty canvas instead.
            page.add_init_script("localStorage.setItem('maiman-welcome', 'off')")
            page.on("dialog", lambda dialog: dialog.accept())
            errors: list[str] = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(url)
            page.wait_for_timeout(1500)
            history_checks(page)
            export_checks(page)
            dock_checks(page)
            readout_checks(page)
            eye_checks(page)
            check("no script errors", not errors, "; ".join(errors))
            browser.close()
    finally:
        httpd.shutdown()

    print(f"\n{len(FAILED)} failed" if FAILED else "\nall passed")
    return len(FAILED)


if __name__ == "__main__":
    sys.exit(main())
