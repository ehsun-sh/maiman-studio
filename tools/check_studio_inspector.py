"""Drive the studio's inspector in a real browser, against a live session server.

The companion of ``tools/check_studio_editing.py`` for the inspector and the
parameter loop: grouped fields, stepping a number with the keyboard and the
wheel, the changed-from-default dot and its reset, editing several blocks as
one, a sweep started from the parameter it varies, and Run after each edit
coalescing a burst of edits into one run. ``tests/test_studio.py`` checks the
page from its text; these are the claims that need a keyboard and an engine.

    pip install playwright
    python tools/check_studio_inspector.py [--browser /path/to/chromium]

It starts the session server itself, on a free loopback port, so Run and the
sweep reach a real engine. Every check prints one line; the exit status is the
number that failed.
"""

from __future__ import annotations

import argparse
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


def field(page: Any, name: str) -> Any:
    return page.locator(f'.field[data-param="{name}"] input, .field[data-param="{name}"] select')


def classes(page: Any, name: str) -> str:
    return str(page.eval_on_selector(f'.field[data-param="{name}"]', "e => e.className"))


def pick(page: Any, label: str, shift: bool = False) -> None:
    page.locator(f'[data-node="{label}"] .node-box').click(modifiers=["Shift"] if shift else [])
    page.wait_for_timeout(80)


def run_checks(page: Any, ground: str) -> None:
    page.evaluate(f"() => document.getElementById('view-ground-{ground}').click()")
    tag = f"[{ground}]"

    # -- 2.2: groups -------------------------------------------------------------
    pick(page, "fib")
    groups = page.eval_on_selector_all(
        ".insp-group", "els => els.map(e => [e.dataset.group, e.dataset.closed === 'true'])"
    )
    names = [g for g, _ in groups]
    check(f"{tag} the fibre's parameters are grouped", len(names) >= 3, ", ".join(names))
    check(f"{tag} Advanced comes last", bool(names) and names[-1] == "Advanced")
    check(f"{tag} and starts folded", bool(groups) and groups[-1][1] is True)

    # -- 2.3 / 2.4: stepping, the dot, one undo per burst -------------------------
    length = field(page, "length")
    start = float(length.input_value())
    length.click()
    page.keyboard.press("ArrowUp")
    page.keyboard.press("ArrowUp")
    page.keyboard.press("Shift+ArrowUp")
    stepped = float(length.input_value())
    check(f"{tag} arrows step the length by 1 and shift by 10", stepped == start + 12, str(stepped))
    check(f"{tag} the edited field carries the changed dot", "changed" in classes(page, "length"))
    page.keyboard.press("Enter")
    focused = page.evaluate("() => document.activeElement.getAttribute('aria-label')")
    check(f"{tag} Enter moves to the next field", focused == "attenuation", str(focused))
    page.locator("#graph").focus()
    page.keyboard.press("Control+z")
    page.wait_for_timeout(80)
    back = float(field(page, "length").input_value())
    check(f"{tag} one undo takes back the whole burst of steps", back == start, str(back))

    att = field(page, "attenuation")
    att.fill("0.3")
    att.press("Enter")
    page.locator('.field[data-param="attenuation"]').hover()
    page.click('.field[data-param="attenuation"] .field-reset')
    check(
        f"{tag} reset puts the default back and clears the dot",
        field(page, "attenuation").input_value() == "0.2"
        and "changed" not in classes(page, "attenuation"),
    )

    # -- 2.3: clamp ----------------------------------------------------------------
    length = field(page, "length")
    length.fill("0")
    length.press("Tab")
    length.click()
    page.keyboard.press("ArrowDown")
    hint = page.text_content("#canvas-hint") or ""
    check(f"{tag} stepping below the minimum is refused and said", "cannot go below" in hint, hint)
    page.locator("#graph").focus()
    page.keyboard.press("Control+z")

    # -- 2.8: several blocks ----------------------------------------------------
    pick(page, "tx")
    pick(page, "lo", shift=True)
    title = page.text_content(".insp-title") or ""
    check(f"{tag} two lasers are edited as one form", "2 blocks" in title, " ".join(title.split()))
    power = field(page, "power")
    check(
        f"{tag} a value they disagree on reads mixed", power.get_attribute("placeholder") == "mixed"
    )
    power.fill("5")
    power.press("Enter")
    captions = [page.text_content(f'[data-node="{n}"] .node-sub') or "" for n in ("tx", "lo")]
    check(f"{tag} the edit lands on both", all("5 dBm" in c for c in captions), str(captions))
    page.locator("#graph").focus()
    page.keyboard.press("Control+z")
    page.wait_for_timeout(80)
    check(
        f"{tag} one undo restores both",
        field(page, "power").get_attribute("placeholder") == "mixed",
    )
    pick(page, "fib", shift=True)
    title = page.text_content(".insp-title") or ""
    check(f"{tag} different kinds get the selection actions", "3 blocks selected" in title)

    # -- 2.9: palette ----------------------------------------------------------
    page.fill("#palette-search", "")
    row = page.locator('.comp[data-type="EDFA"]').last
    row.scroll_into_view_if_needed()
    row.hover()
    page.wait_for_timeout(600)
    tip = " ".join((page.text_content("#palette-tip") or "").split())
    check(f"{tag} a palette row explains itself", "Erbium" in tip and "optical" in tip, tip)
    page.mouse.move(700, 300)
    page.fill("#palette-search", "soft")
    check(
        f"{tag} search matches a port type",
        int(page.text_content("#palette-count") or 0) >= 2,
        page.text_content("#palette-count") or "",
    )
    page.fill("#palette-search", "")


def live_checks(page: Any) -> None:
    # -- 2.4: Run after each edit -------------------------------------------------
    pick(page, "fib")
    page.click("#sim-btn")
    page.click("#sim-autorun")
    check("Run shows auto while the switch is on", page.is_visible("#run-auto"))
    runs: list[str] = []
    page.on("request", lambda r: runs.append(r.url) if "/api/run" in r.url else None)
    field(page, "length").click()
    for _ in range(5):
        page.keyboard.press("ArrowUp")
    page.wait_for_timeout(4000)
    check("five quick steps start one run", len(runs) == 1, str(len(runs)))
    page.click("#sim-btn")
    page.click("#sim-autorun")

    # -- 2.7: sweep from the parameter --------------------------------------------
    page.locator('.field[data-param="length"]').hover()
    page.click('.field[data-param="length"] .field-sweep')
    form = page.evaluate(
        "() => ['sw-node', 'sw-param', 'sw-steps'].map(id => document.getElementById(id).value)"
    )
    check("the sweep button fills the form", form == ["fib", "length", "9"], str(form))
    check(
        "and leaves the range to check",
        page.evaluate("() => document.activeElement.id") == "sw-from",
    )
    page.fill("#sw-steps", "3")
    page.click("#sw-run")
    page.wait_for_selector("#sw-table tbody tr", timeout=120_000)
    rows = page.eval_on_selector_all("#sw-table tbody tr", "rows => rows.length")
    check("the swept points are tabulated under the plot", rows == 3, str(rows))
    check("and can be copied", page.is_visible("#sw-copy"))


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
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            # The checks start on the flagship, as a return visit does; a first
            # visit opens the Welcome panel over an empty canvas instead.
            page.add_init_script("localStorage.setItem('maiman-welcome', 'off')")
            errors: list[str] = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(url)
            page.wait_for_timeout(1500)
            page.click("#lesson-close")
            for ground in ("light", "dark"):
                run_checks(page, ground)
            live_checks(page)
            check("no script errors", not errors, "; ".join(errors))
            browser.close()
    finally:
        httpd.shutdown()

    print(f"\n{len(FAILED)} failed" if FAILED else "\nall passed")
    return len(FAILED)


if __name__ == "__main__":
    sys.exit(main())
