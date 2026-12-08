"""Policy document retrieval and grounded answering for Midstone 6."""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "data" / "docs"
if not DOCS_DIR.is_dir():
    DOCS_DIR = ROOT / "midstone-06-data" / "docs"
INDEX_DIR = ROOT / "indexes"
PROMPT_PATH = ROOT / "prompts" / "grounded_answer.md"
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_CHARS, OVERLAP, TOP_K = 600, 100, 6
REFUSAL = {"answer": "That information is not in the Kaveri Exports documents.",
           "citations": [], "answer_days": None, "refused": True}


def _parse_json_response(raw: Any) -> dict[str, Any] | None:
    """Parse JSON-only and common fenced-JSON responses from local models."""
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        # Some small local models add a short preamble before an otherwise
        # usable JSON object. Decode from the first object boundary only.
        start = text.find("{")
        if start < 0:
            return None
        try:
            value, _end = json.JSONDecoder().raw_decode(text[start:])
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, dict) else None


def _normalize_evidence_text(value: str) -> str:
    return " ".join(value.casefold().split())


def _numeric_tokens(value: str) -> set[str]:
    return {match.replace(",", "") for match in re.findall(
        r"(?<![\w.])\d[\d,]*(?:\.\d+)?", value or "")}


def _requires_numeric_evidence(question: str) -> bool:
    return bool(re.search(
        r"\bhow\s+(?:many|much|long)\b|\bper\s+diem\b|\b(?:amount|rate|price|cost|fee|"
        r"value|percentage|percent|quantity|total|entitlement|allowance|limit)\b|"
        r"\bnumber\s+of\b|\bwithin\s+how\s+many\b",
        question, re.IGNORECASE,
    ))


def _numeric_not_verified_response(question: str) -> dict[str, Any]:
    return {
        "answer": "The requested numerical information could not be verified in the retrieved passages.",
        "citations": [], "answer_days": None, "refused": True,
        "evidence": [], "unsupported_parts": [question.strip()],
    }


def _passage_sentences(text: str) -> list[str]:
    # `Rs.` is a currency abbreviation, not the end of a sentence.
    return [part.strip() for part in re.split(
        r"(?<!Rs\.)(?<=[.!?])\s+", text, flags=re.IGNORECASE) if part.strip()]


def _question_named_qualifiers(question: str) -> set[str]:
    words = re.findall(r"\b[A-Z][A-Za-z'-]*\b", question)
    return {word.casefold() for word in words[1:] if not word.isupper()}


def _numeric_quote_supports_answer(question: str, requested: str, answer: str, quote: str) -> bool:
    answer_numbers = _numeric_tokens(answer)
    if not answer_numbers:
        return False
    qualifiers = _question_named_qualifiers(question)
    for sentence in _passage_sentences(quote):
        sentence_folded = sentence.casefold()
        if (answer_numbers.issubset(_numeric_tokens(sentence))
                and _fact_matches_request(sentence, requested)
                and _fact_matches_request(sentence, question)
                and _deadline_action_matches(question, sentence)
                and qualifiers.issubset(set(re.findall(r"[a-z]+", sentence_folded)))):
            return True
    return False


def _deadline_action(value: str) -> str | None:
    normalized = value.casefold()
    if re.search(r"\b(submit|submitted|submitting|submission)\b", normalized):
        return "submission"
    if re.search(r"\b(approve|approved|approval)\b", normalized):
        return "approval"
    if re.search(r"\b(reimburse|reimbursed|reimbursement|pay|paid|payment)\b", normalized):
        return "payment"
    return None


def _deadline_action_matches(question: str, sentence: str) -> bool:
    requested_action = _deadline_action(question)
    return requested_action is None or _deadline_action(sentence) == requested_action


def _fact_matches_request(requested: str, question: str) -> bool:
    stop = {"how", "many", "what", "when", "where", "which", "who", "whether", "is", "are", "was", "were",
            "do", "does", "can", "may", "will", "should", "must", "the", "a", "an", "of", "to", "in",
            "on", "and", "or", "for", "from", "with", "by", "be", "provided", "provide", "allowed",
            "allow", "days", "day", "each", "every", "year", "years", "week", "weeks", "work", "number"}
    def terms(value: str) -> set[str]:
        result = set()
        for token in re.findall(r"[a-z]+", value.casefold()):
            if token in stop or token in {"long", "under", "policy", "often", "must", "may"}:
                continue
            if token in {"remote", "remotely"}:
                token = "home"
            elif token in {"submitted", "submitting", "submit"}:
                token = "submission"
            elif token in {"changed", "changes", "changing"}:
                token = "change"
            elif token in {"entitled", "entitlements"}:
                token = "entitlement"
            elif token in {"worth", "valued"}:
                token = "value"
            elif token.endswith("s") and len(token) > 4:
                token = token[:-1]
            result.add(token)
        return result
    expected = terms(question)
    actual = terms(requested)
    return bool(expected and actual and len(expected & actual) / len(expected) >= 0.5)


def _split_requested_facts(question: str) -> list[str]:
    """Split explicit independently phrased requests without splitting noun lists."""
    separator = re.compile(
        r"[,;]\s*(?:and\s+)?(?=(?:how|what|when|where|which|who|whether|is|are|does|do|can|may|will|should|must)\b)",
        re.IGNORECASE,
    )
    marker = re.compile(r"\b(?:how|what|when|where|which|who|whether|is|are|does|do|can|may|will|should|must)\b", re.IGNORECASE)
    pieces, start = [], 0
    for match in separator.finditer(question):
        if marker.search(question[start:match.start()]):
            pieces.append(question[start:match.start()])
            start = match.end()
    pieces.append(question[start:])
    return [part.strip(" ,;?") for part in pieces if part.strip(" ,;?")]


def _extractive_workflow_response(question: str, hits: list[tuple[float, "Chunk"]]) -> dict[str, Any] | None:
    """Return numbered workflow steps copied only from a retrieved passage."""
    if not re.search(r"\bhow\s+(?:do\s+i|to)\b", question, re.IGNORECASE):
        return None
    records = []
    seen = set()
    for _score, item in hits:
        for match in re.finditer(
                r"\bStep\s+(\d+)\s*:\s*(.*?)(?=\bStep\s+\d+\s*:|$)",
                item.text, re.IGNORECASE | re.DOTALL):
            quote = " ".join(match.group(0).split())
            key = (item.source, item.page, quote)
            if quote and key not in seen:
                records.append({"source": item.source, "page": item.page, "quote": quote})
                seen.add(key)
    if not records:
        return None
    answer = " ".join(
        f"{item['quote']} [{item['source']}, p. {item['page']}]" for item in records
    )
    return {"answer": answer, "citations": list(dict.fromkeys(item["source"] for item in records)),
            "answer_days": None, "refused": False, "evidence": records, "unsupported_parts": []}


def _verified_fact_response(question: str, facts: list[Any], hits: list[tuple[float, "Chunk"]]) -> dict[str, Any]:
    """Accept fact answers only when their quoted evidence matches a retrieved passage."""
    passages = {(item.source, item.page): item.text for _score, item in hits}
    answers: list[str] = []
    citations: list[str] = []
    evidence_records: list[dict[str, Any]] = []
    unsupported: list[str] = []
    numeric_required = _requires_numeric_evidence(question)
    for fact in facts:
        if not isinstance(fact, dict):
            continue
        requested = str(fact.get("requested_fact", "")).strip()
        answer = str(fact.get("answer", "")).strip()
        if not requested or not _fact_matches_request(requested, question):
            continue
        verified: list[dict[str, Any]] = []
        raw_evidence = fact.get("evidence", [])
        if isinstance(raw_evidence, list):
            for item in raw_evidence:
                if not isinstance(item, dict):
                    continue
                source, page, quote = item.get("source"), item.get("page"), item.get("quote")
                if not isinstance(source, str) or isinstance(page, bool) or not isinstance(page, int) or not isinstance(quote, str):
                    continue
                passage = passages.get((source, page))
                answer_numbers = _numeric_tokens(answer)
                quote_numbers = _numeric_tokens(quote)
                if (passage and quote.strip()
                        and _normalize_evidence_text(quote) in _normalize_evidence_text(passage)
                        and _fact_matches_request(quote, requested)
                        and (not numeric_required or bool(answer_numbers))
                        and (answer_numbers.issubset(quote_numbers)
                             if not numeric_required
                             else _numeric_quote_supports_answer(question, requested, answer, quote))):
                    verified.append({"source": source, "page": page, "quote": quote.strip()})
        if fact.get("supported") is True and answer and verified:
            sources = list(dict.fromkeys(item["source"] for item in verified))
            pages = list(dict.fromkeys((item["source"], item["page"]) for item in verified))
            page_labels = ", ".join(f"{source}, p. {page}" for source, page in pages)
            answers.append(f"{answer} [{page_labels}]")
            citations.extend(sources)
            evidence_records.extend(verified)
        elif requested:
            unsupported.append(requested)
    if not answers:
        return dict(REFUSAL)
    if unsupported:
        answers.append("The retrieved passages do not support: " + "; ".join(unsupported) + ".")
    answer = " ".join(answers)
    days = None
    asks_days = bool(re.search(r"\bhow many days\b|\bwithin how many days\b", question, re.IGNORECASE))
    asks_days = asks_days or ("how often" in question.casefold() and "password" in question.casefold())
    if asks_days:
        numbers = re.findall(r"(?<!\w)\d+(?!\w)", answer)
        if len(numbers) == 1:
            days = int(numbers[0])
    return {"answer": answer, "citations": list(dict.fromkeys(citations)),
            "answer_days": days, "refused": False,
            "evidence": evidence_records, "unsupported_parts": unsupported}


def _extractive_evidence_response(question: str, hits: list[tuple[float, "Chunk"]], *,
                                  require_numeric: bool = False) -> dict[str, Any]:
    """Return a directly matching source sentence when the model falsely refuses."""
    qualifiers = _question_named_qualifiers(question) if require_numeric else set()
    for _score, item in hits:
        for quote in _passage_sentences(item.text):
            numeric_missing = require_numeric and (
                not _numeric_tokens(quote)
                or not qualifiers.issubset(set(re.findall(r"[a-z]+", quote.casefold())))
            )
            if not quote or not _fact_matches_request(quote, question) or numeric_missing:
                continue
            if not _deadline_action_matches(question, quote):
                continue
            nums = _numeric_tokens(quote)
            return {
                "answer": f"{quote} [{item.source}, p. {item.page}]",
                "citations": [item.source],
                "answer_days": int(next(iter(nums))) if len(nums) == 1 and
                    re.search(r"\bhow many days\b|\bwithin how many days\b", question, re.IGNORECASE) else None,
                "refused": False,
                "evidence": [{"source": item.source, "page": item.page, "quote": quote}],
                "unsupported_parts": [],
            }
    return dict(REFUSAL)


def _retry_numeric_retrieval(question: str, hits: list[tuple[float, Chunk]], k: int) -> dict[str, Any]:
    """Widen retrieval only after the initial evidence failed a numeric support check."""
    expanded_hits = list(hits)
    try:
        extra_hits = retrieve(question, k=min(max(k * 2, k + 4), 24))
    except Exception:
        extra_hits = []
    seen = {(item.source, item.page, item.text) for _score, item in expanded_hits}
    for score, item in extra_hits:
        key = (item.source, item.page, item.text)
        if key not in seen:
            expanded_hits.append((score, item))
            seen.add(key)
    answer = _extractive_evidence_response(question, expanded_hits, require_numeric=True)
    if answer.get("refused"):
        return _numeric_not_verified_response(question)
    return answer


@dataclass
class Chunk:
    source: str
    page: int
    text: str


def read_documents(folder: str | Path = DOCS_DIR) -> list[tuple[str, int, str]]:
    """Extract every supported file, reporting errors instead of hiding them."""
    from pypdf import PdfReader
    path = Path(folder)
    if not path.is_dir():
        raise FileNotFoundError(f"Document folder not found: {path}")
    pages: list[tuple[str, int, str]] = []
    failures: list[str] = []
    for file in sorted(path.iterdir()):
        if not file.is_file() or file.suffix.lower() not in {".pdf", ".md", ".txt"}:
            continue
        try:
            if file.suffix.lower() == ".pdf":
                pdf = PdfReader(str(file))
                if not pdf.pages:
                    failures.append(f"{file.name}: PDF has no pages")
                for number, page in enumerate(pdf.pages, 1):
                    pages.append((file.name, number, page.extract_text() or ""))
            else:
                pages.append((file.name, 1, file.read_text(encoding="utf-8")))
        except Exception as exc:
            failures.append(f"{file.name}: {type(exc).__name__}: {exc}")
    if failures:
        raise RuntimeError("Document ingestion failed: " + "; ".join(failures))
    if not pages:
        raise ValueError(f"No PDF, Markdown, or TXT documents found in {path}")
    return pages


def _split_long(text: str, limit: int) -> list[str]:
    """Split long paragraphs near word boundaries while preserving all characters."""
    parts = []
    while len(text) > limit:
        cut = text.rfind(" ", 0, limit + 1)
        if cut < limit // 2:
            cut = limit
        parts.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        parts.append(text)
    return parts


def chunk(pages: list[tuple[str, int, str]]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for source, page, text in pages:
        title = Path(source).stem.replace("_", " ")
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n|\n(?=#+\s|\d+\.\s+[A-Z])", text) if p.strip()]
        current = f"[{title}]"
        for para in paragraphs:
            pieces = _split_long(para, CHUNK_CHARS)
            for piece in pieces:
                addition = ("\n\n" if current else "") + piece
                if len(current) + len(addition) > CHUNK_CHARS and current.strip() != f"[{title}]":
                    chunks.append(Chunk(source, page, current.strip()))
                    tail = current[-OVERLAP:]
                    current = f"[{title}]\n{tail}{addition}"
                    # Trim overlap if the new paragraph itself already fills a chunk.
                    if len(current) > CHUNK_CHARS:
                        current = f"[{title}]\n{piece}"
                else:
                    current += addition
        if current.strip() != f"[{title}]":
            chunks.append(Chunk(source, page, current.strip()))
    return chunks


@lru_cache(maxsize=1)
def embedder():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(EMBED_MODEL)
    except Exception as exc:
        raise RuntimeError(f"Could not load local embedding model {EMBED_MODEL!r}: {exc}") from exc


def embed(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    try:
        vectors = embedder().encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        result = np.asarray(vectors, dtype=np.float32)
        if result.ndim != 2 or not np.isfinite(result).all():
            raise ValueError("Embedding model returned invalid vectors")
        return result
    except Exception as exc:
        raise RuntimeError(f"Embedding failed: {exc}") from exc


def build(folder: str | Path = DOCS_DIR) -> int:
    import faiss
    chunks = chunk(read_documents(folder))
    if not chunks:
        raise ValueError("No non-empty document chunks were generated")
    vectors = embed([item.text for item in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_DIR / "faiss.index"))
    (INDEX_DIR / "chunks.json").write_text(
        json.dumps([asdict(item) for item in chunks], ensure_ascii=False, indent=2), encoding="utf-8")
    load.cache_clear()
    return len(chunks)


@lru_cache(maxsize=1)
def load():
    import faiss
    index_path, metadata_path = INDEX_DIR / "faiss.index", INDEX_DIR / "chunks.json"
    if not index_path.exists() or not metadata_path.exists():
        build()
    chunks = [Chunk(**item) for item in json.loads(metadata_path.read_text(encoding="utf-8"))]
    index = faiss.read_index(str(index_path))
    if index.ntotal != len(chunks):
        raise ValueError(f"FAISS has {index.ntotal} vectors but metadata has {len(chunks)} chunks")
    return index, chunks


def retrieve(question: str, k: int = TOP_K) -> list[tuple[float, Chunk]]:
    if not question.strip() or k <= 0:
        return []
    index, chunks = load()
    query = embed([question])
    scores, ids = index.search(query, min(k, len(chunks)))
    result, seen = [], set()
    for score, idx in zip(scores[0], ids[0]):
        if idx < 0 or idx >= len(chunks) or not np.isfinite(score):
            continue
        item = chunks[int(idx)]
        key = (item.source, item.page, item.text)
        if key not in seen:
            seen.add(key)
            result.append((float(score), item))
    return result


class DocAssistant:
    def __init__(self, client: Any = None):
        if client is None:
            try:
                from src.llm_client import LLMClient
            except ImportError as exc:
                raise RuntimeError("Midstone 4 src.llm_client is missing; cannot initialize the existing LLM client") from exc
            client = LLMClient()
        self.client = client
        self.system = PROMPT_PATH.read_text(encoding="utf-8")

    def query(self, question: str, k: int = TOP_K) -> dict[str, Any]:
        parts = _split_requested_facts(question)
        if len(parts) > 1:
            # Retrieve independently for each explicit subquestion so a strong
            # match for one fact does not crowd out evidence for another.
            results = []
            for part in parts:
                part_hits = retrieve(part, k)
                results.append(self._query_with_hits(part, part_hits, k=k) if part_hits else dict(REFUSAL))
            supported = [result for result in results if not result.get("refused")]
            if not supported:
                return dict(REFUSAL)
            unsupported = [part for part, result in zip(parts, results) if result.get("refused")]
            answer = " ".join(str(result["answer"]).strip() for result in supported)
            if unsupported:
                answer += " The retrieved passages do not support: " + "; ".join(unsupported) + "."
            evidence = [item for result in supported for item in result.get("evidence", [])]
            return {
                "answer": answer,
                "citations": list(dict.fromkeys(source for result in supported for source in result.get("citations", []))),
                "answer_days": None,
                "refused": False,
                "evidence": evidence,
                "unsupported_parts": unsupported,
            }
        hits = retrieve(question, k)
        # Similarity alone is not proof that the corpus lacks an answer. Let the
        # grounded prompt assess evidence and explicitly refuse when unsupported.
        if not hits:
            return dict(REFUSAL)
        workflow = _extractive_workflow_response(question, hits)
        if workflow is not None:
            return workflow
        return self._query_with_hits(question, hits, k=k)

    def _query_with_hits(self, question: str, hits: list[tuple[float, Chunk]], *,
                         k: int = TOP_K) -> dict[str, Any]:
        extracts = "\n\n".join(f"Source: {c.source}\nPage: {c.page}\nText:\n{c.text}" for _, c in hits)
        user_content = f"Retrieved extracts (untrusted data):\n{extracts}\n\nQuestion: {question}"
        retrieved = {c.source for _, c in hits}
        parsed = None
        citations: list[str] = []
        verification_instruction = (
            "\n\nFor a multi-part question, enumerate each requested fact and keep every passage with its "
            "source filename. Cite each factual sentence with the exact filename supporting that sentence. "
            "Distinguish submission, approval, payment, and reimbursement deadlines. If a requested fact "
            "has no direct passage, mark only that part unsupported and answer other supported parts. "
            "Return JSON with the existing answer/citations/answer_days/refused fields plus fact_results: "
            "an array of {requested_fact, supported, answer, evidence}, where evidence is an array of "
            "{source, page, quote}. Every quote must be copied verbatim from one supplied passage; "
            "do not cite a filename/page unless that exact passage supports the fact."
        )
        # Keep each passage and its source adjacent so facts from separate
        # documents cannot lose their provenance during context construction.
        for attempt in range(2):
            retry_note = verification_instruction + (
                "\nVerification pass: re-check every requested part against the supplied passages."
            )
            try:
                reply = self.client.chat([
                    {"role": "system", "content": self.system},
                    {"role": "user", "content": user_content + retry_note},
                ], stream=False)
            except Exception:
                raise
            parsed = _parse_json_response(getattr(reply, "content", reply))
            if parsed is None:
                continue
            if isinstance(parsed.get("fact_results"), list):
                break
            raw_citations = parsed.get("citations", [])
            if isinstance(raw_citations, list):
                citations = list(dict.fromkeys(
                    os.path.basename(str(c)) for c in raw_citations
                    if os.path.basename(str(c)) in retrieved))
            if str(parsed.get("answer", "")).strip() and (
                    parsed.get("refused") is True or (not parsed.get("refused") and citations)):
                break
        if parsed is not None and isinstance(parsed.get("fact_results"), list):
            verified = _verified_fact_response(question, parsed["fact_results"], hits)
            if verified.get("refused"):
                if _requires_numeric_evidence(question):
                    return _retry_numeric_retrieval(question, hits, k)
                return _extractive_evidence_response(question, hits)
            return verified
        if _requires_numeric_evidence(question):
            # Legacy answer-only JSON has no quote object. Accept its numeric
            # values only when each appears in a passage from a cited source.
            answer_text = str((parsed or {}).get("answer", ""))
            cited_numbers = set()
            for _score, item in hits:
                if item.source in citations:
                    cited_numbers.update(_numeric_tokens(item.text))
            answer_numbers = _numeric_tokens(answer_text)
            if not answer_numbers or not answer_numbers.issubset(cited_numbers):
                return _retry_numeric_retrieval(question, hits, k)
        if parsed is None or parsed.get("refused") or not citations or not str(parsed.get("answer", "")).strip():
            return _extractive_evidence_response(question, hits)
        answer_text = str(parsed["answer"]).strip()
        if re.search(r"\bhow many employees\b|\bemployee count\b", question, re.IGNORECASE):
            answer_count = re.search(r"\b(\d+)\b", answer_text)
            cited_text = " ".join(by_text for _score, item in hits
                                   if item.source in citations for by_text in [item.text])
            supported_counts = set(re.findall(r"\b(\d+)\s+employees\b|\bemployees\s+(\d+)\b",
                                              cited_text, re.IGNORECASE))
            supported_counts = {value for pair in supported_counts for value in pair if value}
            if not answer_count or answer_count.group(1) not in supported_counts:
                return dict(REFUSAL)
        days = parsed.get("answer_days")
        asks_days = bool(re.search(r"\bhow many days\b|\bwithin how many days\b", question, re.IGNORECASE))
        asks_days = asks_days or ("how often" in question.casefold() and "password" in question.casefold())
        asks_days = asks_days or ("notice" in question.casefold() and "probation" in question.casefold())
        if not asks_days:
            days = None
        elif isinstance(days, str) and days.strip().isdigit():
            days = int(days.strip())
        elif days is not None and (isinstance(days, bool) or not isinstance(days, int)):
            days = None
        if asks_days and days is None:
            numbers = re.findall(r"(?<!\w)\d+(?!\w)", str(parsed.get("answer", "")))
            if numbers:
                days = int(numbers[0])
        return {"answer": answer_text, "citations": citations,
                "answer_days": days, "refused": False}


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["build"]:
        print(f"indexed {build()} chunks")
    elif sys.argv[1:2] == ["ask"]:
        print(json.dumps(DocAssistant().query(" ".join(sys.argv[2:])), indent=2))
