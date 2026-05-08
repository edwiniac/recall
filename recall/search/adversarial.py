"""
Adversarial Search — find contradictions and conflicts across your files.

Hunts for:
- Numeric contradictions (price/figure changed between docs)
- Factual inconsistencies (different dates for same event)
- Logical conflicts (A says X, B says not-X)
- Semantic opposition (opposite claims about same subject)
"""

from __future__ import annotations

import re
from typing import Optional, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from recall.core.config import RecallConfig
    from recall.indexer.embeddings import EmbeddingEngine
    from recall.search.vector_store import VectorStore


class AdversarialSearch:
    """
    Contradiction hunter. Searches your indexed documents for
    statements that conflict with each other.

    Strategies:
    1. Numeric: find conflicting dollar amounts, dates, percentages
    2. Semantic: embed-cosine similarity search for opposing claims
    3. Entity-based: same entities mentioned with different attributes
    """

    def __init__(
        self,
        config: RecallConfig,
        embedding_engine: EmbeddingEngine,
        vector_store: VectorStore,
    ):
        self.config = config
        self.embedder = embedding_engine
        self.vectors = vector_store

        # Contradiction keywords for initial filtering
        self.contrast_markers = [
            "however", "but", "although", "instead", "contrary",
            "whereas", "nevertheless", "on the other hand", "rather",
            "despite", "yet", "conversely",
        ]

        # Numeric patterns
        self.money_pattern = re.compile(r'[€$]\s*[\d,]+(?:\.\d{2})?')
        self.date_pattern = re.compile(
            r'\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|'
            r'Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+\d{4}\b'
        )
        self.percent_pattern = re.compile(r'\d+(?:\.\d+)?%')

    def find_contradictions(self, limit: int = 10) -> list[dict]:
        """
        Hunt for contradictions across all indexed documents.

        Returns list of contradiction findings with source citations.
        """
        findings = []

        # Strategy 1: Numeric contradictions
        findings.extend(self._find_numeric_contradictions())

        # Strategy 2: Semantic opposition
        findings.extend(self._find_semantic_oppositions())

        # Strategy 3: Date conflicts
        findings.extend(self._find_date_conflicts())

        # Deduplicate and sort by severity
        findings = self._deduplicate(findings)
        findings.sort(key=lambda x: -x["severity"])
        return findings[:limit]

    def _find_numeric_contradictions(self) -> list[dict]:
        """Find conflicting monetary amounts for the same concept."""
        findings = []

        # Search for money mentions and group by surrounding context
        results = self.vectors.search(
            self.embedder.embed_single("price cost payment amount fee budget"),
            top_k=100,
        )

        money_groups: dict[str, list[dict]] = {}
        for r in results:
            amounts = self.money_pattern.findall(r["text"])
            if not amounts:
                continue

            # Group by approximate context (first 50 chars)
            key = r["text"][:50].lower().strip()
            if key not in money_groups:
                money_groups[key] = []
            money_groups[key].append(r)

        # Find groups with different amounts
        for key, items in money_groups.items():
            unique_amounts = set()
            for item in items:
                amounts = self.money_pattern.findall(item["text"])
                unique_amounts.update(a.strip() for a in amounts)

            if len(unique_amounts) > 1:
                findings.append({
                    "type": "numeric_contradiction",
                    "subtype": "money",
                    "context": key[:100],
                    "conflicting_values": list(unique_amounts),
                    "sources": [
                        {
                            "file": item["file_name"],
                            "text": item["text"][:200],
                            "page": item.get("page_number", 1),
                            "line_start": item.get("line_start", 0),
                        }
                        for item in items[:3]
                    ],
                    "severity": 0.7,
                    "explanation": f"Different monetary values for similar context: {', '.join(list(unique_amounts)[:5])}",
                })

        return findings

    def _find_semantic_oppositions(self) -> list[dict]:
        """Find semantically opposing statements about the same topic."""
        findings = []

        # Search for contrast-marker sentences
        query = " ".join(self.contrast_markers[:5])
        results = self.vectors.search(
            self.embedder.embed_single(query),
            top_k=50,
        )

        if len(results) < 2:
            return findings

        # Embed all results and find pairs with high similarity
        # but from different documents
        texts = [r["text"] for r in results]
        if not texts:
            return findings

        embeddings = np.array(self.embedder.embed(texts))

        # Compute pairwise cosine similarity
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1
        normalized = embeddings / norms
        sim_matrix = np.dot(normalized, normalized.T)

        for i in range(len(results)):
            for j in range(i + 1, len(results)):
                sim = sim_matrix[i, j]
                # High similarity + different files + contains contrast markers
                if sim > 0.7 and results[i]["file_name"] != results[j]["file_name"]:
                    has_contrast_i = any(m in results[i]["text"].lower() for m in self.contrast_markers)
                    has_contrast_j = any(m in results[j]["text"].lower() for m in self.contrast_markers)

                    if has_contrast_i or has_contrast_j:
                        findings.append({
                            "type": "semantic_opposition",
                            "similarity": float(sim),
                            "sources": [
                                {
                                    "file": results[i]["file_name"],
                                    "text": results[i]["text"][:200],
                                    "page": results[i].get("page_number", 1),
                                    "line_start": results[i].get("line_start", 0),
                                },
                                {
                                    "file": results[j]["file_name"],
                                    "text": results[j]["text"][:200],
                                    "page": results[j].get("page_number", 1),
                                    "line_start": results[j].get("line_start", 0),
                                },
                            ],
                            "severity": 0.5,
                            "explanation": f"Semantically similar statements ({sim:.2f}) from different files with contrast markers — possible contradiction.",
                        })

        return findings

    def _find_date_conflicts(self) -> list[dict]:
        """Find conflicting dates for the same event/subject."""
        findings = []

        results = self.vectors.search(
            self.embedder.embed_single("deadline date scheduled planned"),
            top_k=80,
        )

        date_groups: dict[str, list[dict]] = {}
        for r in results:
            dates = self.date_pattern.findall(r["text"])
            if not dates:
                continue

            # Group by context (skip the date itself)
            context = self.date_pattern.sub("__DATE__", r["text"][:80]).lower().strip()
            if context not in date_groups:
                date_groups[context] = []
            date_groups[context].append(r)

        for context, items in date_groups.items():
            unique_dates = set()
            for item in items:
                dates = self.date_pattern.findall(item["text"])
                unique_dates.update(dates)

            if len(unique_dates) > 1:
                findings.append({
                    "type": "date_conflict",
                    "context": context[:150],
                    "conflicting_dates": list(unique_dates),
                    "sources": [
                        {
                            "file": item["file_name"],
                            "text": item["text"][:200],
                            "page": item.get("page_number", 1),
                            "line_start": item.get("line_start", 0),
                        }
                        for item in items[:3]
                    ],
                    "severity": 0.6,
                    "explanation": f"Different dates for similar context: {', '.join(list(unique_dates)[:5])}",
                })

        return findings

    def _deduplicate(self, findings: list[dict]) -> list[dict]:
        """Remove duplicate findings by source file overlap."""
        seen_pairs = set()
        unique = []
        for finding in findings:
            sources = tuple(
                sorted(s["file"] for s in finding.get("sources", [])[:2])
            )
            if sources not in seen_pairs:
                seen_pairs.add(sources)
                unique.append(finding)
        return unique

    def search_specific(self, topic: str) -> list[dict]:
        """
        Search for contradictions on a specific topic.
        "Show me where I contradicted myself about the Q3 budget."
        """
        results = self.vectors.search(self.embedder.embed_single(topic), top_k=50)

        if len(results) < 2:
            return []

        texts = [r["text"] for r in results]
        embeddings = np.array(self.embedder.embed(texts))
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1
        normalized = embeddings / norms
        sim_matrix = np.dot(normalized, normalized.T)

        contradictions = []
        for i in range(len(results)):
            for j in range(i + 1, len(results)):
                sim = sim_matrix[i, j]
                if sim > 0.6:
                    # Check for negation/contrast words that indicate opposition
                    text_i_lower = results[i]["text"].lower()
                    text_j_lower = results[j]["text"].lower()

                    opposition_score = self._opposition_score(text_i_lower, text_j_lower)

                    if opposition_score > 0:
                        contradictions.append({
                            "topic": topic,
                            "similarity": float(sim),
                            "opposition_score": opposition_score,
                            "sources": [
                                {
                                    "file": results[i]["file_name"],
                                    "text": results[i]["text"][:300],
                                    "page": results[i].get("page_number", 1),
                                },
                                {
                                    "file": results[j]["file_name"],
                                    "text": results[j]["text"][:300],
                                    "page": results[j].get("page_number", 1),
                                },
                            ],
                            "explanation": (
                                f"Possible contradiction about '{topic}' between "
                                f"'{results[i]['file_name']}' and '{results[j]['file_name']}'"
                            ),
                        })

        return sorted(contradictions, key=lambda x: -x["opposition_score"])

    def _opposition_score(self, text_a: str, text_b: str) -> float:
        """Score how much two texts oppose each other."""
        negations = ["not", "no", "never", "neither", "nothing", "none", "cannot", "can't", "don't", "won't"]

        a_has_negation = any(f" {n} " in f" {text_a} " for n in negations)
        b_has_negation = any(f" {n} " in f" {text_b} " for n in negations)

        # If one has negation and the other doesn't, that's a potential contradiction
        if a_has_negation != b_has_negation:
            return 0.5

        # Both have contrast markers
        a_contrast = sum(1 for m in self.contrast_markers if m in text_a)
        b_contrast = sum(1 for m in self.contrast_markers if m in text_b)
        if a_contrast > 0 and b_contrast > 0:
            return 0.4

        return 0.0
