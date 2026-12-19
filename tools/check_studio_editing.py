"""Drive the studio in a real browser and check the editing gestures a text test cannot.

``tests/test_studio.py`` checks the page from its text, which is what the CI gate
runs. Some claims only mean something with a pointer and a keyboard on the
page -- a right-*click* opening the canvas menu while a right-*drag* pans, an
autosave surviving a reload, a paste landing with fresh labels -- and this
script makes them, in both grounds, against the file as it is on disk.

    pip install playwright
    python tools/check_studio_editing.py [--browser /path/to/chromium]

It needs no server: the page opens off disk, which is one of the two ways it is
used. Every check prints one line; the exit status is the number that failed.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
STUDIO = ROOT / "src" / "maiman" / "studio" / "index.html"

#: The drag threshold DESIGN.md records: a right press that moves no more than
#: this is a click and opens the menu; one that moves further pans.
CTX_SLOP_PX = 3

FAILED: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILED.append(name)


def view_box(page: Any) -> str:
    return str(page.eval_on_selector("#graph", "e => e.getAttribute('viewBox')"))


def bed_point(page: Any) -> tuple[float, float]:
    """A point on the canvas with nothing drawn under it."""
    box = page.locator("#graph").bounding_box()
    for fx, fy in ((0.97, 0.95), (0.03, 0.95), (0.97, 0.05), (0.5, 0.97)):
        x, y = box["x"] + box["width"] * fx, box["y"] + box["height"] * fy
        hit = page.evaluate(
            "([x, y]) => { const e = document.elementFromPoint(x, y);"
            " return e && e.id === 'graph'; }",
            [x, y],
        )
        if hit:
            return x, y
    return box["x"] + 6, box["y"] + box["height"] - 6


def block_point(page: Any, label: str) -> tuple[float, float]:
    box = page.locator(f'[data-node="{label}"] .node-box').bounding_box()
    return box["x"] + box["width"] / 2, box["y"] + 8


def right_press(page: Any, x: float, y: float, move: float = 0.0) -> None:
    page.mouse.move(x, y)
    page.mouse.down(button="right")
    if move:
        page.mouse.move(x + move, y, steps=4)
    page.mouse.up(button="right")


def ctx_group(page: Any) -> str | None:
    return page.evaluate(
        "() => { const m = document.getElementById('ctx-menu');"
        " if (m.hidden) return null;"
        " const g = [...m.querySelectorAll('.ctx-group')].find(g => !g.hidden);"
        " return g ? g.dataset.ctx : null; }"
    )


def state(page: Any, expression: str) -> Any:
    return page.evaluate(f"() => {expression}")


def run_checks(page: Any, ground: str) -> None:
    page.evaluate(f"() => document.getElementById('view-ground-{ground}').click()")
    tag = f"[{ground}]"

    # -- 1.6 / 1.14: right-click opens the menu, right-drag pans ---------------
    x, y = bed_point(page)
    before = view_box(page)
    right_press(page, x, y)
    check(f"{tag} right-click on the bed opens the canvas menu", ctx_group(page) == "bed")
    check(f"{tag} and does not move the view", view_box(page) == before)
    page.keyboard.press("Escape")
    check(f"{tag} Escape closes it", ctx_group(page) is None)

    right_press(page, x, y, move=CTX_SLOP_PX)
    check(f"{tag} a {CTX_SLOP_PX} px wobble is still a click", ctx_group(page) == "bed")
    page.keyboard.press("Escape")

    right_press(page, x, y, move=40)
    check(f"{tag} a right-drag pans", view_box(page) != before, view_box(page))
    check(f"{tag} and opens no menu", ctx_group(page) is None)
    page.keyboard.press("Control+0")

    bx, by = block_point(page, "map")
    right_press(page, bx, by)
    check(f"{tag} right-click on a block opens the block's menu", ctx_group(page) == "node")
    check(
        f"{tag} the S-matrix row is absent on a block that has none",
        state(page, "document.getElementById('ctx-smatrix').hidden") is True,
    )
    page.keyboard.press("Escape")

    # -- 1.4: zoom to fit --------------------------------------------------------
    page.keyboard.press("Control+0")
    page.locator("#graph").focus()
    page.keyboard.press("Shift+Digit1")
    check(f"{tag} shift+1 fits the schematic", view_box(page) != "0 0 1000 530", view_box(page))
    page.keyboard.press("Control+0")


def editing_checks(page: Any) -> None:
    nodes = "PROJECT_NODES()"
    page.evaluate(
        "() => { window.PROJECT_NODES = () =>"
        " document.querySelectorAll('[data-node].node-g').length; }"
    )
    blocks = state(page, f"{nodes}")

    # -- 1.1: an edit marks the document ----------------------------------------
    clean_title = page.title()
    bx, by = block_point(page, "map")
    page.mouse.click(bx, by)
    page.keyboard.press("ArrowRight")
    check("an arrow nudges the selected block one unit", "●" in page.title(), page.title())
    check("and the title bar wears the dot", page.title() != clean_title)
    page.keyboard.press("Control+Z")

    # -- 1.5: select all, copy, paste -------------------------------------------
    page.mouse.click(*bed_point(page))
    page.keyboard.press("Control+A")
    selected = state(page, "document.querySelectorAll('.node-g.selected').length")
    check("ctrl+A selects every block", selected == blocks, f"{selected} of {blocks}")
    page.keyboard.press("Control+C")
    page.keyboard.press("Control+V")
    after = state(page, f"{nodes}")
    check("ctrl+C, ctrl+V pastes a copy of every block", after == 2 * blocks, f"{after}")
    labels = state(page, "[...document.querySelectorAll('.node-g')].map(g => g.dataset.node)")
    check("and every pasted block has a label of its own", len(set(labels)) == len(labels))
    page.keyboard.press("Control+Z")
    check(
        "one ctrl+Z takes the whole paste back",
        state(page, f"{nodes}") == blocks,
        str(state(page, f"{nodes}")),
    )

    # -- 1.10: the Run button counts what the engine will refuse ---------------
    page.locator(".wire-grab").first.dispatch_event("pointerdown")
    page.keyboard.press("Delete")
    badge = state(page, "document.getElementById('run-problems').textContent")
    check("deleting a wire puts a count on Run", badge == "1", repr(badge))
    page.keyboard.press("Control+Z")

    # -- 1.8: the side panels ----------------------------------------------------
    page.keyboard.press("Control+B")
    hidden = state(page, "getComputedStyle(document.getElementById('palette')).display")
    check("ctrl+B hides the palette", hidden == "none", hidden)
    page.keyboard.press("Control+B")
    page.set_viewport_size({"width": 900, "height": 800})
    page.wait_for_timeout(100)
    shown = state(page, "getComputedStyle(document.getElementById('palette')).display")
    check("below 940 px the palette starts closed", shown == "none", shown)
    page.keyboard.press("Control+B")
    position = state(page, "getComputedStyle(document.getElementById('palette')).position")
    check("and opens over the canvas", position == "absolute", position)
    page.keyboard.press("Control+B")
    page.set_viewport_size({"width": 1440, "height": 900})

    # -- 1.2: the autosave survives a reload --------------------------------------
    page.mouse.click(*block_point(page, "map"))
    page.keyboard.press("Shift+ArrowDown")
    page.wait_for_timeout(700)
    saved = state(page, "localStorage.getItem('maiman-autosave') !== null")
    check("an edit is autosaved within a second", saved)
    page.reload()
    page.wait_for_timeout(500)
    # Since Phase 4 a reload in the same session is a return visit (4.1), which
    # puts the autosaved project back without asking; a new session offers it.
    check(
        "a reload puts the unsaved project back, marked changed", "●" in page.title(), page.title()
    )
    bar = state(page, "!document.getElementById('recover-bar').hidden")
    check("and does not also offer it", not bar)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--browser", help="a Chromium executable, if Playwright has none")
    args = parser.parse_args()

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("needs Playwright: pip install playwright", file=sys.stderr)
        return 2

    launch: Callable[..., Any]
    with sync_playwright() as playwright:
        launch = playwright.chromium.launch
        browser = launch(executable_path=args.browser) if args.browser else launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        # The checks start on the flagship, as a return visit does; a first
        # visit opens the Welcome panel over an empty canvas instead.
        page.add_init_script("localStorage.setItem('maiman-welcome', 'off')")
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(STUDIO.as_uri())
        page.wait_for_timeout(500)
        # The lesson panel opens over the left of the canvas; the checks want
        # the whole schematic reachable.
        page.click("#lesson-close")
        for ground in ("light", "dark"):
            run_checks(page, ground)
        editing_checks(page)
        check("no script errors", not errors, "; ".join(errors))
        browser.close()

    print(f"\n{len(FAILED)} failed" if FAILED else "\nall passed")
    return len(FAILED)


if __name__ == "__main__":
    sys.exit(main())
