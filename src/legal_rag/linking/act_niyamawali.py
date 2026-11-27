"""Act <-> Niyamawali linking prototype (§9): exact/normalized, char TF-IDF, and structural signals."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from legal_rag.config import Settings, get_settings
from legal_rag.extraction.normalize import devanagari_to_ascii_digits, normalize_nfc

# Hand-seeded Nepali statutory Act <-> Niyamawali pairs supplemented by cited titles in docs
SEED_ACTS = [
    {"id": "act-muluki-dewaani-2074", "title": "मुलुकी देवानी संहिता, २०७४"},
    {"id": "act-muluki-karyabidhi-2074", "title": "मुलुकी देवानी कार्यविधि संहिता, २०७४"},
    {"id": "act-muluki-aparadh-2074", "title": "मुलुकी अपराध संहिता, २०७४"},
    {"id": "act-shram-2074", "title": "श्रम ऐन, २०७४"},
    {"id": "act-nyaya-prashasan-2073", "title": "न्याय प्रशासन ऐन, २०७३"},
    {"id": "act-sarbochcha-2048", "title": "सर्वोच्च अदालत ऐन, २०४८"},
    {"id": "act-bhrastachar-2059", "title": "भ्रष्टाचार निवारण ऐन, २०५९"},
    {"id": "act-jagga-2034", "title": "जग्गा प्राप्ति ऐन, २०३४"},
]

SEED_RULES = [
    {
        "id": "rule-shram-2075",
        "title": "श्रम नियमावली, २०७५",
        "preamble": "श्रम ऐन, २०७४ को दफा १८३ ले दिएको अधिकार प्रयोग गरी नेपाल सरकारले बनाएको नियमावली",
    },
    {
        "id": "rule-muluki-karyabidhi-2075",
        "title": "मुलुकी देवानी कार्यविधि नियमावली, २०७५",
        "preamble": "मुलुकी देवानी कार्यविधि संहिता, २०७४ को दफा २८४ बमोजिम बनेको नियमावली",
    },
    {
        "id": "rule-sarbochcha-2074",
        "title": "सर्वोच्च अदालत नियमावली, २०७४",
        "preamble": "सर्वोच्च अदालत ऐन, २०४८ को दफा ११ ले दिएको अधिकार प्रयोग गरी बनाएको नियमावली",
    },
    {
        "id": "rule-nyaya-prashasan-2073",
        "title": "न्याय प्रशासन नियमावली, २०७३",
        "preamble": "न्याय प्रशासन ऐन, २०७३ बमोजिम बनेको नियमावली",
    },
    {
        "id": "rule-jagga-2034",
        "title": "जग्गा प्राप्ति नियमावली, २०३४",
        "preamble": "जग्गा प्राप्ति ऐन, २०३४ को दफा ४२ बमोजिम बनेको",
    },
]

ENABLING_CLAUSE_RE = re.compile(
    r"([ऀ-ॿ\s\(\),\-]{3,70}?(?:ऐन|संहिता)(?:,\s*[०-९0-9]{4})?)\s*को\s*दफा\s*([०-९0-9]+)"
)


def normalize_statute_base(title: str) -> str:
    """Strip ऐन/संहिता/नियमावली/नियमाली, 4-digit BS years, punctuation, and whitespace."""
    t = devanagari_to_ascii_digits(normalize_nfc(title))
    t = re.sub(r"\b(?:19|20|21)\d{2}\b", "", t)
    t = re.sub(r"(?:ऐन|संहिता|नियमावली|नियमाली|नियम)", "", t)
    t = re.sub(r"[,\.\(\)\-–—।:\s]+", " ", t).strip()
    return t


def _char_ngrams(text: str, min_n: int = 2, max_n: int = 4) -> Counter[str]:
    counts: Counter[str] = Counter()
    for word in text.split():
        padded = f" {word} "
        for n in range(min_n, max_n + 1):
            for i in range(max(0, len(padded) - n + 1)):
                counts[padded[i : i + n]] += 1
    return counts


def _char_tfidf_similarity_matrix(
    left_texts: List[str],
    right_texts: List[str],
) -> List[List[float]]:
    """Lightweight char n-gram TF-IDF cosine similarity without heavy ML runtime deps."""
    all_docs = [_char_ngrams(t) for t in left_texts + right_texts]
    n_docs = len(all_docs)
    df: Counter[str] = Counter()
    for d in all_docs:
        for gram in d:
            df[gram] += 1

    def _vec(tf_counts: Counter[str]) -> Dict[str, float]:
        vec: Dict[str, float] = {}
        for gram, tf in tf_counts.items():
            idf = math.log((1.0 + n_docs) / (1.0 + df[gram])) + 1.0
            vec[gram] = float(tf) * idf
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm > 0:
            for gram in vec:
                vec[gram] /= norm
        return vec

    left_vecs = [_vec(d) for d in all_docs[: len(left_texts)]]
    right_vecs = [_vec(d) for d in all_docs[len(left_texts) :]]

    matrix: List[List[float]] = []
    for lv in left_vecs:
        row: List[float] = []
        for rv in right_vecs:
            sim = sum(lv[g] * rv[g] for g in lv if g in rv)
            row.append(sim)
        matrix.append(row)
    return matrix


def link_acts_and_rules(
    acts: Optional[List[Dict[str, str]]] = None,
    rules: Optional[List[Dict[str, str]]] = None,
    fuzzy_threshold: float = 0.65,
    review_threshold: float = 0.72,
) -> List[Dict[str, Any]]:
    """Link Acts to Niyamawali using exact base match, enabling-clause regex, and char TF-IDF."""
    acts_list = list(acts or SEED_ACTS)
    rules_list = list(rules or SEED_RULES)
    if not acts_list or not rules_list:
        return []

    act_bases = [normalize_statute_base(a["title"]) for a in acts_list]
    rule_bases = [normalize_statute_base(r["title"]) for r in rules_list]
    sim_matrix = _char_tfidf_similarity_matrix(act_bases, rule_bases)

    edges: List[Dict[str, Any]] = []
    for r_idx, rule in enumerate(rules_list):
        r_base = rule_bases[r_idx]
        preamble = normalize_nfc(rule.get("preamble", ""))

        # 1. Structural enabling-section signal
        enabling_match = ENABLING_CLAUSE_RE.search(preamble)
        enabling_act_base = (
            normalize_statute_base(enabling_match.group(1)) if enabling_match else ""
        )

        best_idx = -1
        best_score = 0.0
        best_method = "fuzzy_char_tfidf"
        evidence = ""

        for a_idx, act in enumerate(acts_list):
            a_base = act_bases[a_idx]
            if enabling_act_base and enabling_act_base == a_base:
                best_idx = a_idx
                best_score = 0.98
                best_method = "structural_enabling_clause"
                evidence = enabling_match.group(0) if enabling_match else preamble[:80]
                break
            if a_base and a_base == r_base:
                best_idx = a_idx
                best_score = 0.95
                best_method = "exact_normalized_base"
                evidence = f"{act['title']} <-> {rule['title']}"
                break
            score = float(sim_matrix[a_idx][r_idx])
            if score > best_score:
                best_score = score
                best_idx = a_idx
                best_method = "fuzzy_char_tfidf"
                evidence = f"base_sim({a_base} <-> {r_base})={score:.2f}"

        if best_idx >= 0 and best_score >= fuzzy_threshold:
            status = "confirmed" if best_score >= review_threshold else "needs_hitl_confirm"
            edges.append(
                {
                    "act_id": acts_list[best_idx]["id"],
                    "act_title": acts_list[best_idx]["title"],
                    "rules_id": rule["id"],
                    "rules_title": rule["title"],
                    "method": best_method,
                    "score": round(best_score, 4),
                    "evidence_span": evidence,
                    "status": status,
                }
            )
    return edges


def generate_act_rule_links(settings: Optional[Settings] = None) -> List[Dict[str, Any]]:
    """Combine seeded statutes with any Acts/Rules cited in processed docs and save links."""
    settings = settings or get_settings()
    acts = list(SEED_ACTS)
    rules = list(SEED_RULES)
    seen_act_titles = {normalize_nfc(a["title"]) for a in acts}
    seen_rule_titles = {normalize_nfc(r["title"]) for r in rules}

    for p in sorted(settings.processed_dir.glob("*.json")):
        doc = json.loads(p.read_text(encoding="utf-8"))
        cits = doc.get("citations", {})
        for idx, a in enumerate(cits.get("acts", [])):
            t = normalize_nfc(a.get("name", ""))
            if t and t not in seen_act_titles:
                seen_act_titles.add(t)
                acts.append({"id": f"doc-act-{len(acts)+1}", "title": t})
        for idx, r in enumerate(cits.get("rules", [])):
            t = normalize_nfc(r.get("name", ""))
            if t and t not in seen_rule_titles:
                seen_rule_titles.add(t)
                rules.append({"id": f"doc-rule-{len(rules)+1}", "title": t, "preamble": ""})

    edges = link_acts_and_rules(acts=acts, rules=rules)
    settings.act_rule_links_path.parent.mkdir(parents=True, exist_ok=True)
    settings.act_rule_links_path.write_text(
        json.dumps({"links": edges}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return edges
