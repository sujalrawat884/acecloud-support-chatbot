from pathlib import Path
import json
import sys

try:
    from rapidfuzz import fuzz
except ModuleNotFoundError:
    print("rapidfuzz is not installed. Run: python -m pip install rapidfuzz", file=sys.stderr)
    raise


DOCS_DIR = Path("acecloud_docs")
REPORT_FILE = Path("acecloud_fuzzy_duplicate_report.json")
SIMILARITY_THRESHOLD = 92


def normalize_text(text):
    return " ".join((text or "").split()).strip().lower()


def load_documents():
    documents = []
    for json_path in sorted(DOCS_DIR.glob("*.json")):
        if json_path.name == REPORT_FILE.name:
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

        documents.append(
            {
                "file": json_path.name,
                "url": document.get("url", ""),
                "title": document.get("title", ""),
                "category": document.get("category", ""),
                "content": content,
            }
        )

    return documents


def score_documents(left, right):
    title_score = fuzz.token_set_ratio(left["title"], right["title"])
    content_score = fuzz.token_set_ratio(left["content"], right["content"])
    partial_score = fuzz.partial_ratio(left["content"], right["content"])
    combined_score = round((content_score * 0.7) + (partial_score * 0.3))

    return {
        "title_score": title_score,
        "content_score": content_score,
        "partial_score": partial_score,
        "combined_score": combined_score,
    }


def find_near_duplicates(documents):
    matches = []
    total = len(documents)

    for left_index in range(total):
        left = documents[left_index]
        for right_index in range(left_index + 1, total):
            right = documents[right_index]
            scores = score_documents(left, right)
            if scores["combined_score"] < SIMILARITY_THRESHOLD:
                continue

            matches.append(
                {
                    "left": {
                        "file": left["file"],
                        "url": left["url"],
                        "title": left["title"],
                    },
                    "right": {
                        "file": right["file"],
                        "url": right["url"],
                        "title": right["title"],
                    },
                    "scores": scores,
                }
            )

    return sorted(matches, key=lambda item: item["scores"]["combined_score"], reverse=True)


def main():
    if not DOCS_DIR.exists():
        print(f"Missing folder: {DOCS_DIR}")
        raise SystemExit(1)

    documents = load_documents()
    matches = find_near_duplicates(documents)

    with REPORT_FILE.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "threshold": SIMILARITY_THRESHOLD,
                "document_count": len(documents),
                "match_count": len(matches),
                "matches": matches,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Checked {len(documents)} documents")
    print(f"Near-duplicate matches: {len(matches)}")
    print(f"Report written to {REPORT_FILE}")


if __name__ == "__main__":
    main()