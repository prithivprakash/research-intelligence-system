"""Click through the web app in a real browser (Microsoft Edge or Chrome via Playwright).

    pip install playwright
    python scripts/ui_test.py                       # server at http://127.0.0.1:8000
    python scripts/ui_test.py --browser chrome --headed

Needs a running server with a Groq key (it asks 2 questions). It uploads one small
document and deletes it again, and deletes the conversation it creates.
"""

import argparse
import sys
import tempfile
from pathlib import Path

from playwright.sync_api import Page, expect, sync_playwright

NOTE = (
    "# UI test note\n\nThe Kestrel corpus was assembled in 2029 by the Halcyon group. "
    "It contains 9,431 annotated abstracts about volcanic soil chemistry."
)
results: list[tuple[str, bool]] = []


def check(name: str, condition: bool) -> None:
    results.append((name, condition))
    print(f"{'PASS' if condition else 'FAIL'}  {name}", flush=True)


def step(name: str, action) -> None:
    """Run an assertion-style step; a timeout or failed expectation counts as FAIL."""
    try:
        action()
        check(name, True)
    except Exception as exc:  # noqa: BLE001 - report and continue with the next step
        check(f"{name} ({type(exc).__name__}: {str(exc).splitlines()[0][:120]})", False)


def last_answer(page: Page):
    return page.locator(".msg.bot:not(.typing)").last


def run(page: Page, base: str, note_path: Path) -> None:
    page.on("dialog", lambda dialog: dialog.accept())  # confirm() prompts for deletes
    page.goto(base + "/")

    step("page loads with title", lambda: expect(page).to_have_title("Research Intelligence"))
    step("server status is green", lambda: expect(page.locator("#status .dot.ok")).to_be_visible())

    # Upload through the Documents dialog.
    page.click("#open-docs")
    step("documents dialog lists the index", lambda: expect(page.locator("#doc-count")).to_contain_text("Indexed documents (", timeout=60_000))
    page.set_input_files("#files", str(note_path))
    step("file upload succeeds", lambda: expect(page.locator("#upload-log")).to_contain_text(f"✓ {note_path.name}", timeout=60_000))
    page.fill("#doc-filter", note_path.stem)
    step("filter finds the new document", lambda: expect(page.locator("#doc-rows tr")).to_have_count(1))
    page.locator("#docs [data-close]").click()

    # Ask a question with Enter.
    page.click("#new-chat")
    page.fill("#question", "How many abstracts are in the Kestrel corpus?")
    page.press("#question", "Enter")
    step("answer appears", lambda: expect(page.locator(".msg.bot.typing")).to_have_count(0, timeout=90_000))
    step("answer is correct and cited", lambda: (
        expect(last_answer(page)).to_contain_text("9,431"),
        expect(last_answer(page).locator(".cite").first).to_be_visible(),
    ))
    last_answer(page).locator(".cite").first.click()
    step("citation opens its source passage", lambda: (
        expect(last_answer(page).locator("details.source[open]")).to_have_count(1),
        expect(last_answer(page).locator("details.source[open]")).to_contain_text(note_path.name),
    ))

    # Follow-up uses the conversation.
    page.fill("#question", "Who assembled it, and in which year?")
    page.click("#send")
    step("follow-up answered from history", lambda: (
        expect(page.locator(".msg.bot.typing")).to_have_count(0, timeout=90_000),
        expect(last_answer(page)).to_contain_text("Halcyon"),
        expect(last_answer(page).locator(".meta")).to_contain_text("Searched for"),
    ))

    session_hash = page.evaluate("location.hash")
    check("URL links to the conversation", session_hash.startswith("#s="))
    step("conversation listed in sidebar", lambda: expect(page.locator(".session.active")).to_contain_text("Kestrel"))

    # Reload restores the conversation from the server.
    page.reload()
    step("reload restores both turns", lambda: expect(page.locator(".msg.user")).to_have_count(2))

    # New chat, then reopen from the sidebar.
    page.click("#new-chat")
    step("new chat shows welcome", lambda: expect(page.locator(".welcome")).to_be_visible())
    page.locator(".session", has_text="Kestrel").locator("button.open").click()
    step("sidebar reopens the conversation", lambda: expect(page.locator(".msg.bot:not(.typing)")).to_have_count(2))

    # Off-topic question.
    page.fill("#question", "What is the best recipe for lemon cake?")
    page.press("#question", "Enter")
    step("off-topic question says not found", lambda: (
        expect(page.locator(".msg.bot.typing")).to_have_count(0, timeout=90_000),
        expect(page.locator(".msg.bot.notfound").last).to_contain_text("Not found"),
    ))

    # Delete the conversation and the document through the UI.
    row = page.locator(".session", has_text="Kestrel")
    row.hover()
    row.locator(".icon-btn").click()
    step("conversation deleted", lambda: expect(page.locator(".session", has_text="Kestrel")).to_have_count(0))
    page.click("#open-docs")
    page.fill("#doc-filter", note_path.stem)
    page.locator("#doc-rows tr .icon-btn").click()
    step("document deleted", lambda: expect(page.locator("#doc-rows")).to_contain_text("No match"))
    page.locator("#docs [data-close]").click()

    # Phone-sized layout: no sideways scrolling, menu button works.
    page.set_viewport_size({"width": 390, "height": 800})
    page.goto(base + "/")
    page.wait_for_selector("#question")
    check("phone layout has no horizontal scroll", page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"))
    page.click("#menu")
    step("phone menu opens the sidebar", lambda: expect(page.locator("#sidebar.open")).to_be_visible())


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--browser", choices=["msedge", "chrome"], default="msedge")
    parser.add_argument("--headed", action="store_true", help="show the browser window")
    parser.add_argument("--screenshot", type=Path, help="save a screenshot of the final page")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as folder, sync_playwright() as playwright:
        note = Path(folder) / "ui-test-kestrel.md"
        note.write_text(NOTE, encoding="utf-8")
        browser = playwright.chromium.launch(channel=args.browser, headless=not args.headed)
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        try:
            run(page, args.url.rstrip("/"), note)
        finally:
            if args.screenshot:
                page.screenshot(path=str(args.screenshot))
            browser.close()

    passed = sum(ok for _, ok in results)
    print(f"\n{passed}/{len(results)} UI checks passed")
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
