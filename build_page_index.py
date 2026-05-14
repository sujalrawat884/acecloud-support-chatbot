from pathlib import Path
import argparse
import hashlib
import json
import re
import sys


DOCS_DIR = Path("acecloud_docs")
DEFAULT_OUTPUT_FILE = Path("page_index.json")
DEFAULT_MARKDOWN_DIR = Path("pageindex_md")
MAX_CHARS_PER_CHUNK = 1800
MIN_CHARS_PER_CHUNK = 220


def normalize_text(text):
    return re.sub(r"\s+", " ", text or "").strip()


def slugify(text):
    normalized = normalize_text(text).lower()
    normalized = re.sub(r"[^a-z0-9]+", "-", normalized)
    normalized = re.sub(r"-+", "-", normalized).strip("-")
    return normalized or "untitled"


def markdown_escape(text):
    return normalize_text(text).replace("#", "\\#")


def stable_id(*parts):
    digest = hashlib.sha1("||".join(normalize_text(str(part)) for part in parts).encode("utf-8")).hexdigest()
    return digest[:16]


def split_long_text(text, max_chars=MAX_CHARS_PER_CHUNK, min_chars=MIN_CHARS_PER_CHUNK):
    cleaned_text = normalize_text(text)
    if len(cleaned_text) <= max_chars:
        return [cleaned_text] if cleaned_text else []

    paragraphs = [normalize_text(paragraph) for paragraph in re.split(r"\n{2,}", text) if normalize_text(paragraph)]
    chunks = []
    current = []
    current_length = 0

    for paragraph in paragraphs:
        paragraph_length = len(paragraph)
        if current and current_length + paragraph_length + 2 > max_chars:
            chunk = "\n\n".join(current).strip()
            if chunk:
                chunks.append(chunk)
            current = [paragraph]
            current_length = paragraph_length
            continue

        current.append(paragraph)
        current_length += paragraph_length + 2

    if current:
        chunk = "\n\n".join(current).strip()
        if chunk:
            chunks.append(chunk)

    if chunks and len(chunks[-1]) < min_chars and len(chunks) > 1:
        chunks[-2] = f"{chunks[-2]}\n\n{chunks[-1]}".strip()
        chunks.pop()

    return chunks or [cleaned_text]


def load_documents(docs_dir):
    documents = []
    for json_path in sorted(docs_dir.glob("*.json")):
        if json_path.name == DEFAULT_OUTPUT_FILE.name:
            continue

        try:
            with json_path.open("r", encoding="utf-8") as handle:
                document = json.load(handle)
        except Exception:
            continue

        if not isinstance(document, dict):
            continue

        content = normalize_text(document.get("content", ""))
        if not content:
            continue

        sections = document.get("sections", []) or []
        documents.append(
            {
                "file": json_path.name,
                "url": document.get("url", ""),
                "title": document.get("title", ""),
                "path": document.get("path", ""),
                "topic_path": document.get("topic_path", []),
                "category": document.get("category", ""),
                "content": content,
                "sections": sections,
                "links": document.get("links", []),
            }
        )

    return documents


def build_page_record(document):
    title = normalize_text(document.get("title", ""))
    page_id = stable_id(document.get("url", ""), title)
    section_chunks = []

    sections = document.get("sections", []) or []
    if sections:
        for section_index, section in enumerate(sections):
            heading = normalize_text(section.get("heading", ""))
            section_content = normalize_text(section.get("content", ""))
            if not heading and not section_content:
                continue

            chunk_text = "\n\n".join(part for part in [heading, section_content] if part).strip()
            if not chunk_text:
                continue

            for chunk_index, chunk in enumerate(split_long_text(chunk_text)):
                section_chunks.append(
                    {
                        "chunk_id": f"{page_id}-s{section_index + 1}-c{chunk_index + 1}",
                        "page_id": page_id,
                        "page_title": title,
                        "page_url": document.get("url", ""),
                        "category": document.get("category", ""),
                        "topic_path": document.get("topic_path", []),
                        "heading": heading,
                        "section_index": section_index + 1,
                        "chunk_index": chunk_index + 1,
                        "text": chunk,
                        "links": document.get("links", []),
                        "source_file": document.get("file", ""),
                    }
                )
    else:
        for chunk_index, chunk in enumerate(split_long_text(document.get("content", ""))):
            section_chunks.append(
                {
                    "chunk_id": f"{page_id}-c{chunk_index + 1}",
                    "page_id": page_id,
                    "page_title": title,
                    "page_url": document.get("url", ""),
                    "category": document.get("category", ""),
                    "topic_path": document.get("topic_path", []),
                    "heading": "",
                    "section_index": 0,
                    "chunk_index": chunk_index + 1,
                    "text": chunk,
                    "links": document.get("links", []),
                    "source_file": document.get("file", ""),
                }
            )

    page_summary = section_chunks[0]["text"][:400] if section_chunks else document.get("content", "")[:400]

    return {
        "page_id": page_id,
        "url": document.get("url", ""),
        "title": title,
        "path": document.get("path", ""),
        "topic_path": document.get("topic_path", []),
        "category": document.get("category", ""),
        "summary": page_summary,
        "links": document.get("links", []),
        "chunks": section_chunks,
    }


def document_to_markdown(document):
    title = normalize_text(document.get("title", ""))
    url = normalize_text(document.get("url", ""))
    path = normalize_text(document.get("path", ""))
    category = normalize_text(document.get("category", ""))
    topic_path = " / ".join(part for part in document.get("topic_path", []) if normalize_text(part))

    lines = [f"# {title or 'Untitled'}"]
    if category:
        lines.append(f"- Category: {markdown_escape(category)}")
    if topic_path:
        lines.append(f"- Topic Path: {markdown_escape(topic_path)}")
    if path:
        lines.append(f"- Path: {markdown_escape(path)}")
    if url:
        lines.append(f"- Source: {url}")

    if document.get("sections"):
        for section in document.get("sections", []):
            heading = normalize_text(section.get("heading", ""))
            section_content = normalize_text(section.get("content", ""))
            if heading:
                lines.append("")
                lines.append(f"## {heading}")
            if section_content:
                lines.append(section_content)
    else:
        content = normalize_text(document.get("content", ""))
        if content:
            lines.append("")
            lines.append(content)

    links = [link for link in document.get("links", []) if normalize_text(link)]
    if links:
        lines.append("")
        lines.append("## Links")
        for link in links:
            lines.append(f"- {link}")

    return "\n".join(lines).strip() + "\n"


def build_page_index(documents):
    pages = []
    chunks = []

    for document in documents:
        page_record = build_page_record(document)
        pages.append(page_record)
        chunks.extend(page_record["chunks"])

    return {
        "version": 1,
        "document_count": len(documents),
        "page_count": len(pages),
        "chunk_count": len(chunks),
        "pages": pages,
        "chunks": chunks,
    }


def write_markdown_corpus(documents, markdown_dir):
    markdown_dir.mkdir(parents=True, exist_ok=True)
    written_files = []

    for document in documents:
        slug = slugify(document.get("path", "") or document.get("title", "") or document.get("file", ""))
        markdown_path = markdown_dir / f"{slug}.md"
        markdown_path.write_text(document_to_markdown(document), encoding="utf-8")
        written_files.append(markdown_path)

    manifest = {
        "markdown_dir": str(markdown_dir),
        "document_count": len(written_files),
        "files": [str(path) for path in written_files],
    }
    (markdown_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Build a vectorless PageIndex from the cleaned AceCloud docs.")
    parser.add_argument(
        "--docs-dir",
        default=str(DOCS_DIR),
        help="Directory containing the cleaned per-page JSON files.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_FILE),
        help="Path for the generated PageIndex JSON file.",
    )
    parser.add_argument(
        "--markdown-dir",
        default=str(DEFAULT_MARKDOWN_DIR),
        help="Directory for generated Markdown documents that can be indexed by PageIndexClient.",
    )
    parser.add_argument(
        "--emit-markdown",
        action="store_true",
        help="Write Markdown files alongside the JSON manifest.",
    )
    args = parser.parse_args()

    docs_dir = Path(args.docs_dir)
    if not docs_dir.exists():
        print(f"Missing docs directory: {docs_dir}", file=sys.stderr)
        raise SystemExit(1)

    documents = load_documents(docs_dir)
    page_index = build_page_index(documents)

    output_path = Path(args.output)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(page_index, handle, ensure_ascii=False, indent=2)

    if args.emit_markdown:
        markdown_manifest = write_markdown_corpus(documents, Path(args.markdown_dir))
        print(f"Wrote Markdown corpus to {markdown_manifest['markdown_dir']}")

    print(f"Built page index for {page_index['page_count']} pages")
    print(f"Chunks: {page_index['chunk_count']}")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()