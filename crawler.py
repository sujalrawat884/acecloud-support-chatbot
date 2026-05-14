from collections import deque
from pathlib import Path
from urllib.parse import urljoin, urlparse, urlunparse
import argparse
import hashlib
import json
import os
import re

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright


BASE_URL = "https://docs.acecloud.ai/knowledge-base"
BASE_HOST = urlparse(BASE_URL).netloc
BASE_PREFIX = "/knowledge-base"

OUTPUT_DIR = Path("acecloud_docs")
MERGED_OUTPUT_FILE = Path("acecloud_complete_docs.json")

HTML_REMOVE_SELECTORS = (
    "script",
    "style",
    "noscript",
    "iframe",
    "form",
    "input",
    "textarea",
    "select",
    "option",
    "button",
    "svg",
    "img",
    "header",
    "footer",
    "nav",
    "aside",
)

UI_LINE_PREFIXES = (
    "copy page",
    "more",
    "on this page",
    "last updated",
    "powered by gitbook",
    "this site uses cookies to deliver its service and to analyze traffic.",
)

UI_EXACT_LINES = {
    "accept",
    "reject",
    "close",
    "ctrl",
    "bars",
    "search",
    "desktop",
    "moon",
    "sun-bright",
    "xmark",
    "circle-info",
    "chevron-down",
    "chevron-left",
    "chevron-right",
    "chevron-up",
    "copy",
    "block-quote",
    "hashtag",
    "arrow-up-right",
    "envelope",
    "gitbook",
}

HEADING_TAGS = ("h1", "h2", "h3", "h4", "h5", "h6")

def normalize_text(text):
    return re.sub(r"\s+", " ", text or "").strip()

def normalize_heading(text):
    normalized = normalize_text(text)
    normalized = re.sub(r"^Direct link to heading\s*", "", normalized, flags=re.I)
    normalized = re.sub(r"^[^A-Za-z0-9]+", "", normalized)
    return normalize_text(normalized)

def canonicalize_url(raw_url, base_url=BASE_URL):
    if not raw_url:
        return None

    absolute_url = urljoin(base_url, raw_url)
    parsed = urlparse(absolute_url)

    if parsed.netloc != BASE_HOST:
        return None
    path = parsed.path.rstrip("/") or "/"
    if not path.startswith(BASE_PREFIX):
        return None
    return urlunparse((parsed.scheme, parsed.netloc, path, "", "", ""))

def document_slug(url):
    path = urlparse(url).path.rstrip("/")
    if path == "/knowledge-base":
        return "index"

    slug = path.removeprefix("/knowledge-base/")
    return slug.replace("/", "_") or "index"

def is_empty_document(document):
    return not normalize_text(document.get("content", ""))

def build_metadata(url):
    path = urlparse(url).path.rstrip("/")
    parts = [part for part in path.split("/") if part]
    topic_path = parts[1:] if len(parts) > 1 else []
    return {
        "path": path,
        "topic_path": topic_path,
        "category": topic_path[0] if topic_path else "",
    }

def cleanup_lines(lines, title, headings):
    heading_lookup = {normalize_text(heading).lower(): level for level, heading in headings}
    title_lower = normalize_text(title).lower()

    cleaned_lines = []
    last_line = None

    for raw_line in lines:
        line = normalize_text(raw_line)
        if not line:
            continue

        lower = line.lower()
        if lower == title_lower:
            continue

        if lower in UI_EXACT_LINES:
            continue

        if any(lower.startswith(prefix) for prefix in UI_LINE_PREFIXES):
            continue
        if line == last_line:
            continue

        cleaned_lines.append(line)
        last_line = line

    sections = []
    current_section = {"heading": None, "level": 0, "lines": []}
    def flush_current():
        if current_section["lines"] or current_section["heading"]:
            sections.append(
                {
                    "heading": current_section["heading"],
                    "level": current_section["level"],
                    "content": "\n".join(current_section["lines"]).strip(),
                }
            )

    for line in cleaned_lines:
        lower = line.lower()
        if lower in heading_lookup and lower != title_lower:
            flush_current()
            current_section = {
                "heading": line,
                "level": heading_lookup[lower],
                "lines": [],
            }
            continue

        current_section["lines"].append(line)

    flush_current()

    if not sections and cleaned_lines:
        sections = [
            {
                "heading": None,
                "level": 0,
                "content": "\n".join(cleaned_lines).strip(),
            }
        ]

    content_parts = []
    for section in sections:
        if section["heading"]:
            content_parts.append(section["heading"])
        if section["content"]:
            content_parts.append(section["content"])

    return {
        "content": "\n\n".join(content_parts).strip(),
        "sections": sections,
    }

def extract_page_document(page, url):
    page.wait_for_load_state("domcontentloaded")
    try:
        page.wait_for_load_state("networkidle", timeout=10000)
    except PlaywrightTimeoutError:
        pass

    main = page.locator("main")
    if main.count() == 0:
        root = page.locator("body")
    else:
        root = main.first

        extracted = root.evaluate(
                r"""
                (element) => {
                    const clone = element.cloneNode(true);
                    const removeSelectors = [
                        'script',
                        'style',
                        'noscript',
                        'iframe',
                        'form',
                        'input',
                        'textarea',
                        'select',
                        'option',
                        'button',
                        'svg',
                        'img',
                        'header',
                        'footer',
                        'nav',
                        'aside',
                    ];

                    for (const selector of removeSelectors) {
                        clone.querySelectorAll(selector).forEach((node) => node.remove());
                    }

                    clone.querySelectorAll('a[href^="#"]').forEach((link) => {
                        const text = (link.textContent || '').trim().toLowerCase();
                        if (text.startsWith('direct link to heading')) {
                            link.remove();
                        }
                    });

                    clone.querySelectorAll('[aria-label], [role], [id], [class]').forEach((node) => {
                        const attrs = [
                            node.getAttribute('aria-label') || '',
                            node.getAttribute('role') || '',
                            node.getAttribute('id') || '',
                            node.getAttribute('class') || '',
                        ].join(' ').toLowerCase();

                        if (
                            attrs.includes('sidebar') ||
                            attrs.includes('breadcrumb') ||
                            attrs.includes('toc') ||
                            attrs.includes('table-of-contents') ||
                            attrs.includes('menu') ||
                            attrs.includes('search') ||
                            attrs.includes('theme') ||
                            attrs.includes('cookie')
                        ) {
                            node.remove();
                        }
                    });

                    const headings = Array.from(clone.querySelectorAll('h1, h2, h3, h4, h5, h6')).map((heading) => ({
                        level: Number(heading.tagName.slice(1)),
                        text: (heading.textContent || '').replace(/^Direct link to heading\s*/i, '').trim(),
                    }));

                    const titleNode = clone.querySelector('h1');
                    const title = titleNode ? (titleNode.textContent || '').trim() : '';
                    const blockSelectors = 'h1, h2, h3, h4, h5, h6, p, li, blockquote, pre, table';
                    const blocks = [];

                    const nodes = Array.from(clone.querySelectorAll(blockSelectors));
                    for (const node of nodes) {
                        let ancestor = node.parentElement;
                        let blocked = false;

                        while (ancestor && ancestor !== clone) {
                            if (ancestor.matches && ancestor.matches(blockSelectors)) {
                                if (!(node.tagName === 'LI' && ancestor.tagName === 'LI')) {
                                    blocked = true;
                                    break;
                                }
                            }
                            ancestor = ancestor.parentElement;
                        }

                        if (blocked) {
                            continue;
                        }

                        const text = (node.innerText || node.textContent || '').trim();
                        if (text) {
                            blocks.push(text);
                        }
                    }

                    const links = Array.from(clone.querySelectorAll('a[href]')).map((anchor) => anchor.getAttribute('href'));

                    return { title, blocks, headings, links };
                }
                """
        )

        title = normalize_heading(extracted.get("title", ""))
        lines = extracted.get("blocks", [])
        headings = []
        for heading in extracted.get("headings", []):
                heading_text = normalize_heading(heading.get("text", ""))
                if heading_text:
                        headings.append((heading.get("level", 0), heading_text))

        cleaned = cleanup_lines(lines, title, headings)
        links = []
        for raw_link in extracted.get("links", []):
                normalized_link = canonicalize_url(raw_link, base_url=url)
                if normalized_link:
                        links.append(normalized_link)

        unique_links = []
        seen_links = set()
        for link in links:
                if link in seen_links:
                        continue
                seen_links.add(link)
                unique_links.append(link)

        document = {
                "url": url,
                "title": title or page.title(),
                **build_metadata(url),
                "content": cleaned["content"],
                "sections": cleaned["sections"],
                "links": unique_links,
        }

        return document

def write_document(document):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    file_path = OUTPUT_DIR / f"{document_slug(document['url'])}.json"
    with file_path.open("w", encoding="utf-8") as handle:
        json.dump(document, handle, ensure_ascii=False, indent=2)

def load_existing_documents():
    documents = []
    if not OUTPUT_DIR.exists():
        return documents

    for json_path in sorted(OUTPUT_DIR.glob("*.json")):
        if json_path.name == MERGED_OUTPUT_FILE.name:
            continue

        try:
            with json_path.open("r", encoding="utf-8") as handle:
                document = json.load(handle)
        except Exception:
            continue

        if isinstance(document, dict) and document.get("url"):
            documents.append(document)

    return documents

def dedupe_documents(documents):
    unique_documents = []
    seen = set()

    for document in documents:
        content = normalize_text(document.get("content", ""))
        if not content:
            continue

        canonical_url = canonicalize_url(document.get("url", ""))
        url_key = canonical_url or normalize_text(document.get("url", "")).rstrip("/")
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        dedupe_key = (url_key, content_hash)

        if dedupe_key in seen:
            continue

        seen.add(dedupe_key)
        unique_documents.append(document)

    return unique_documents

def save_merged_documents(documents):
    with MERGED_OUTPUT_FILE.open("w", encoding="utf-8") as handle:
        json.dump(documents, handle, ensure_ascii=False, indent=2)

def crawl_site(start_url=BASE_URL):
    visited = set()
    queue = deque([canonicalize_url(start_url) or start_url])
    collected_documents = []

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 1600})
        page = context.new_page()

        while queue:
            url = queue.popleft()
            canonical_url = canonicalize_url(url)
            if not canonical_url or canonical_url in visited:
                continue

            visited.add(canonical_url)
            print(f"Crawling: {canonical_url}")

            try:
                page.goto(canonical_url, wait_until="domcontentloaded", timeout=60000)
                document = extract_page_document(page, canonical_url)
            except Exception as exc:
                print(f"Error crawling {canonical_url}: {exc}")
                continue

            if is_empty_document(document):
                continue

            collected_documents.append(document)
            write_document(document)

            for link in document.get("links", []):
                if link not in visited:
                    queue.append(link)

        browser.close()

    return collected_documents

def rebuild_merged_output_from_disk():
    documents = dedupe_documents(load_existing_documents())
    save_merged_documents(documents)
    print(f"\nCleaned documents collected: {len(documents)}")

def main():
    parser = argparse.ArgumentParser(description="Crawl and clean AceCloud knowledge base docs for RAG.")
    parser.add_argument(
        "--clean-only",
        action="store_true",
        help="Rebuild the merged output from the documents already on disk.",
    )
    parser.add_argument(
        "--start-url",
        default=BASE_URL,
        help="Override the starting URL for the crawl.",
    )
    args = parser.parse_args()

    if args.clean_only:
        rebuild_merged_output_from_disk()
        return

    documents = crawl_site(args.start_url)
    deduped_documents = dedupe_documents(documents)
    save_merged_documents(deduped_documents)

    print(f"\nTotal documents collected: {len(deduped_documents)}")

if __name__ == "__main__":
    main()
