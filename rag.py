"""Week 3: policy retrieval. Local BM25 keyword search over policies/*.md."""
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

POLICY_DIR = Path(__file__).parent / "policies"
MIN_SCORE = 1.5
STOP = set("a an and are as at be been but by can could did do does for from get got has have how i if in is it its "
           "me my no not of on or our please so that the their them there this to was we what when where will with "
           "would you your hello hi thanks order product item customer support".split())


def tokens(text):
    out = []
    for word in re.findall(r"[a-z]+", text.lower()):
        if word in STOP:
            continue
        for suffix in ("lation", "ing", "ed", "s"):
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                word = word[: -len(suffix)]
                break
        if len(word) > 3 and word[-1] == word[-2]:
            word = word[:-1]
        out.append(word)
    return out


@lru_cache(maxsize=1)
def load_chunks():
    chunks = []
    for path in sorted(POLICY_DIR.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        # handles files whether or not they have a top-level "# Title" before "##"
        for section in re.split(r"(?:^|\n)## ", raw)[1:]:
            title, _, body = section.partition("\n")
            text = body.strip()
            slug = title.strip().lower().replace(" ", "-")
            terms = Counter(tokens(f"{path.stem.replace('_', ' ')} {title} {text}"))
            chunks.append({
                "id": f"{path.stem}#{slug}",
                "topic": path.stem,
                "text": text,
                "terms": terms,
                "length": sum(terms.values()),
            })
    return tuple(chunks)


def search_policies(query, top_k=3):
    if not isinstance(query, str) or not query.strip():
        return []

    chunks = load_chunks()
    if not chunks:
        raise RuntimeError("No policy documents found.")

    avg_len = sum(c["length"] for c in chunks) / len(chunks)
    q_terms = set(tokens(query))
    if not q_terms:
        return []

    scored = []
    for c in chunks:
        score = 0.0
        for term in q_terms:
            tf = c["terms"][term]
            if not tf:
                continue
            df = sum(1 for d in chunks if term in d["terms"])
            idf = math.log(1 + (len(chunks) - df + 0.5) / (df + 0.5))
            score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * c["length"] / avg_len))
        if score >= MIN_SCORE:
            scored.append((score, c))

    scored.sort(key=lambda pair: -pair[0])
    return [
        {"citation": c["id"], "topic": c["topic"], "text": c["text"], "score": round(s, 2)}
        for s, c in scored[:top_k]
    ]
