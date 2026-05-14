from collections import Counter
from pathlib import Path
import argparse
import json
import math
import re
import sys


PAGE_INDEX_FILE = Path("page_index.json")

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "be",
    "can",
    "do",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "my",
    "of",
    "on",
    "or",
    "the",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "will",
    "you",
    "your",
}

QUERY_EXPANSIONS = {
    "stop": ["shut", "off", "shutdown", "suspend", "pause", "terminate"],
    "stopping": ["shut", "off", "shutdown", "suspend", "pause", "terminate"],
    "shut": ["off", "shutdown"],
    "shutoff": ["shut", "off"],
    "instance": ["vm", "server"],
    "instances": ["vm", "server"],
    "billing": ["charge", "charges", "invoice", "cost"],
}


def normalize_text(text):
    return re.sub(r"\s+", " ", text or "").strip().lower()


def tokenize(text):
    return re.findall(r"[a-z0-9]+", normalize_text(text))


def build_query_terms(query):
    base_terms = [term for term in tokenize(query) if term not in STOPWORDS]
    expanded_terms = list(base_terms)
    for term in base_terms:
        expanded_terms.extend(QUERY_EXPANSIONS.get(term, []))

    deduped_terms = []
    seen_terms = set()
    for term in expanded_terms:
        if term not in seen_terms:
            seen_terms.add(term)
            deduped_terms.append(term)
    return deduped_terms


def load_page_index(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_document_frequency(chunks):
    document_frequency = Counter()
    for chunk in chunks:
        terms = set(tokenize(chunk.get("text", "")))
        terms.update(tokenize(chunk.get("page_title", "")))
        terms.update(tokenize(chunk.get("heading", "")))
        terms.update(tokenize(chunk.get("category", "")))
        document_frequency.update(terms)
    return document_frequency


def score_chunk(query_terms, chunk, document_frequency, total_documents):
    if not query_terms:
        return 0.0

    text_terms = tokenize(chunk.get("text", ""))
    title_terms = tokenize(chunk.get("page_title", ""))
    heading_terms = tokenize(chunk.get("heading", ""))
    category_terms = tokenize(chunk.get("category", ""))
    combined_terms = text_terms + title_terms + heading_terms + category_terms
    combined_counter = Counter(combined_terms)

    matched_terms = set(query_terms) & set(combined_terms)
    if not matched_terms:
        return 0.0

    tf_idf_score = 0.0
    for term in matched_terms:
        term_frequency = combined_counter[term]
        inverse_document_frequency = math.log((total_documents + 1) / (document_frequency.get(term, 0) + 1)) + 1.0
        if term in heading_terms:
            term_frequency += 2
        if term in title_terms:
            term_frequency += 2
        if term in category_terms:
            term_frequency += 1
        tf_idf_score += term_frequency * inverse_document_frequency

    query_set = set(query_terms)
    overlap_ratio = len(matched_terms) / max(len(query_set), 1)
    phrase_bonus = 0.0
    joined_text = normalize_text(chunk.get("text", ""))
    joined_title = normalize_text(chunk.get("page_title", ""))
    joined_heading = normalize_text(chunk.get("heading", ""))
    query_phrase = " ".join(query_terms)
    if query_phrase and query_phrase in joined_text:
        phrase_bonus += 3.0
    if query_phrase and query_phrase in joined_title:
        phrase_bonus += 4.0
    if query_phrase and query_phrase in joined_heading:
        phrase_bonus += 2.0

    return tf_idf_score + (overlap_ratio * 4.0) + phrase_bonus


def retrieve_chunks(page_index, query, top_k=5):
    chunks = page_index.get("chunks", []) or []
    query_terms = build_query_terms(query)
    if not chunks or not query_terms:
        return []

    document_frequency = build_document_frequency(chunks)
    scored_chunks = []
    for chunk in chunks:
        score = score_chunk(query_terms, chunk, document_frequency, len(chunks))
        if score > 0:
            scored_chunks.append((score, chunk))

    scored_chunks.sort(key=lambda item: (item[0], len(item[1].get("text", ""))), reverse=True)
    return scored_chunks[:top_k]


def format_context(results):
    lines = []
    for rank, (score, chunk) in enumerate(results, start=1):
        lines.append(f"[{rank}] {chunk.get('page_title', '').strip()}")
        if chunk.get("heading"):
            lines.append(f"Heading: {chunk['heading']}")
        lines.append(f"Category: {chunk.get('category', '')}")
        lines.append(f"Source: {chunk.get('page_url', '')}")
        lines.append(f"Score: {score:.2f}")
        lines.append(chunk.get("text", ""))
        lines.append("")
    return "\n".join(lines).strip()


def split_sentences(text):
    cleaned_text = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned_text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", cleaned_text)
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def build_answer(query, results):
    if not results:
        return "I could not find a relevant answer in the indexed docs."

    _, best_chunk = results[0]
    text = best_chunk.get("text", "")
    sentences = split_sentences(text)
    if not sentences:
        return "I found a relevant page, but there was not enough text to summarize."

    if len(sentences) == 1:
        answer = sentences[0]
    else:
        answer = " ".join(sentences[:4])

    if query.lower().startswith("how") and not answer.lower().startswith(("step", "to ", "first", "click", "login", "open")):
        answer = f"{answer}"

    sources = []
    seen_urls = set()
    for _, chunk in results[:3]:
        url = chunk.get("page_url", "")
        if url and url not in seen_urls:
            seen_urls.add(url)
            sources.append(url)

    lines = ["Answer:", answer, ""]
    if sources:
        lines.append("Sources:")
        for source in sources:
            lines.append(f"- {source}")
    return "\n".join(lines).strip()


def main():
    parser = argparse.ArgumentParser(description="Vectorless RAG retrieval over the generated PageIndex.")
    parser.add_argument("query", help="Question to retrieve context for.")
    parser.add_argument("--index", default=str(PAGE_INDEX_FILE), help="Path to page_index.json.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve.")
    parser.add_argument("--json", action="store_true", help="Print structured JSON instead of plain text.")
    parser.add_argument("--context", action="store_true", help="Also print the retrieved context blocks.")
    args = parser.parse_args()

    index_path = Path(args.index)
    if not index_path.exists():
        print(f"Missing page index: {index_path}", file=sys.stderr)
        raise SystemExit(1)

    page_index = load_page_index(index_path)
    results = retrieve_chunks(page_index, args.query, top_k=args.top_k)

    payload = {
        "query": args.query,
        "top_k": args.top_k,
        "expanded_query_terms": build_query_terms(args.query),
        "matches": [
            {
                "score": round(score, 4),
                "page_id": chunk.get("page_id", ""),
                "page_title": chunk.get("page_title", ""),
                "heading": chunk.get("heading", ""),
                "category": chunk.get("category", ""),
                "page_url": chunk.get("page_url", ""),
                "chunk_id": chunk.get("chunk_id", ""),
                "text": chunk.get("text", ""),
            }
            for score, chunk in results
        ],
    }

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    print(f"Query: {args.query}")
    print(f"Matches: {len(results)}")
    print()
    print(build_answer(args.query, results))
    if args.context:
        print()
        print("Retrieved Context:")
        print(format_context(results))


if __name__ == "__main__":
    main()