#!/usr/bin/env python3
"""Standalone fixed-hop GraphRAG over existing KG artifacts.

This runner does not import or monkeypatch LightRAG retrieval code. It only reads
pre-built KG/text artifacts as storage:

- vdb_entities.json
- vdb_relationships.json
- kv_store_text_chunks.json

Modes:
- fixed: expand graph for fixed hops, rank relations, map relations to chunks.
- adaptive_snr: online hop-level AdaptiveSNR over the graph expansion loop;
  final relation/chunk selection uses the same capped packer as fixed mode.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SEP = "<SEP>"

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "had", "has", "have", "how", "in", "into", "is", "it",
    "its", "may", "most", "of", "on", "or", "that", "the", "their", "this",
    "to", "was", "were", "what", "when", "where", "which", "who", "why",
    "with", "your", "about", "type", "types", "common", "patient", "patients",
}

TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_+\-/]*")


def terms(text: Any) -> set[str]:
    if text is None:
        return set()
    out = set()
    for tok in TOKEN_RE.findall(str(text).lower()):
        if len(tok) > 1 and tok not in STOPWORDS:
            out.add(tok)
    return out


def overlap(query_terms: set[str], doc_terms: set[str]) -> float:
    if not query_terms or not doc_terms:
        return 0.0
    return len(query_terms & doc_terms) / max(len(query_terms), 1)


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / max(len(a | b), 1)


def rough_tokens(text: str) -> int:
    return max(1, int(len(text) / 4))


def split_source_ids(source_id: Any) -> list[str]:
    if not source_id:
        return []
    return [x.strip() for x in str(source_id).split(SEP) if x.strip()]


@dataclass
class Entity:
    name: str
    content: str
    chunk_ids: list[str]
    term_set: set[str]


@dataclass
class Relation:
    rid: str
    src: str
    tgt: str
    content: str
    chunk_ids: list[str]
    term_set: set[str]
    hop: int = 0
    score: float = 0.0


@dataclass
class Chunk:
    cid: str
    content: str
    tokens: int
    term_set: set[str]
    score: float = 0.0
    support_relations: list[str] | None = None


class KGStore:
    def __init__(self, workspace: Path):
        self.workspace = workspace
        self.entities: dict[str, Entity] = {}
        self.relations: dict[str, Relation] = {}
        self.chunks: dict[str, Chunk] = {}
        self.adj: dict[str, list[str]] = defaultdict(list)

    def load(self) -> None:
        ent_path = self.workspace / "vdb_entities.json"
        rel_path = self.workspace / "vdb_relationships.json"
        chunk_path = self.workspace / "kv_store_text_chunks.json"
        if not ent_path.exists() or not rel_path.exists() or not chunk_path.exists():
            raise FileNotFoundError(
                f"Missing KG artifacts under {self.workspace}. Required: "
                "vdb_entities.json, vdb_relationships.json, kv_store_text_chunks.json"
            )

        raw_chunks = json.loads(chunk_path.read_text())
        for cid, item in raw_chunks.items():
            content = str(item.get("content", ""))
            self.chunks[cid] = Chunk(
                cid=cid,
                content=content,
                tokens=int(item.get("tokens", rough_tokens(content))),
                term_set=terms(content),
                support_relations=[],
            )

        raw_entities = json.loads(ent_path.read_text()).get("data", [])
        for item in raw_entities:
            name = str(item.get("entity_name", "")).strip()
            if not name:
                continue
            content = str(item.get("content", name))
            chunk_ids = split_source_ids(item.get("source_id"))
            self.entities[name] = Entity(
                name=name,
                content=content,
                chunk_ids=chunk_ids,
                term_set=terms(name + "\n" + content),
            )

        raw_relations = json.loads(rel_path.read_text()).get("data", [])
        for item in raw_relations:
            rid = str(item.get("__id__", "")).strip()
            src = str(item.get("src_id", "")).strip()
            tgt = str(item.get("tgt_id", "")).strip()
            if not rid or not src or not tgt:
                continue
            content = str(item.get("content", ""))
            chunk_ids = split_source_ids(item.get("source_id"))
            rel = Relation(
                rid=rid,
                src=src,
                tgt=tgt,
                content=content,
                chunk_ids=chunk_ids,
                term_set=terms(src + "\n" + tgt + "\n" + content),
            )
            self.relations[rid] = rel
            self.adj[src].append(rid)
            self.adj[tgt].append(rid)
            for cid in chunk_ids:
                if cid in self.chunks:
                    self.chunks[cid].support_relations.append(rid)


def select_seed_entities(store: KGStore, query: str, seed_top_k: int) -> tuple[list[str], dict[str, float]]:
    q_terms = terms(query)
    scored: list[tuple[float, str]] = []
    query_lower = query.lower()
    for ent in store.entities.values():
        lexical = overlap(q_terms, ent.term_set)
        name_terms = terms(ent.name)
        name_hit = 0.25 if name_terms and name_terms <= q_terms else 0.0
        substring_hit = 0.15 if ent.name.lower() in query_lower else 0.0
        score = min(1.0, lexical + name_hit + substring_hit)
        scored.append((score, ent.name))
    scored.sort(key=lambda x: (-x[0], x[1]))
    seeds = [name for score, name in scored[:seed_top_k]]
    seed_scores = {name: score for score, name in scored[: max(seed_top_k, 64)]}
    return seeds, seed_scores


def score_relation_candidate(
    rel0: Relation,
    q_terms: set[str],
    seed_scores: dict[str, float],
    hop: int,
) -> Relation:
    rel = Relation(
        rid=rel0.rid,
        src=rel0.src,
        tgt=rel0.tgt,
        content=rel0.content,
        chunk_ids=rel0.chunk_ids,
        term_set=rel0.term_set,
        hop=hop,
    )
    query_signal = overlap(q_terms, rel.term_set)
    src_seed = seed_scores.get(rel.src, 0.0)
    tgt_seed = seed_scores.get(rel.tgt, 0.0)
    endpoint_signal = max(src_seed, tgt_seed)
    hop_prior = 1.0 / max(hop, 1)
    chunk_support = min(1.0, len(rel.chunk_ids) / 5.0)
    rel.score = min(
        1.0,
        0.55 * query_signal
        + 0.25 * endpoint_signal
        + 0.15 * hop_prior
        + 0.05 * chunk_support,
    )
    return rel


def build_fixed_hop_relation_candidates(
    store: KGStore,
    seeds: list[str],
    seed_scores: dict[str, float],
    query: str,
    fixed_hops: int,
    frontier_cap: int,
) -> tuple[list[Relation], dict[str, Any]]:
    q_terms = terms(query)
    visited_relations: set[str] = set()
    visited_entities: set[str] = set(seeds)
    frontier: set[str] = set(seeds)
    candidates: dict[str, Relation] = {}
    frontier_size_by_hop: list[int] = []
    next_frontier_size_by_hop: list[int] = []
    scanned_relations_by_hop: list[int] = []
    candidate_relations_by_hop: list[int] = []
    visited_entities_by_hop: list[int] = []

    for hop in range(1, fixed_hops + 1):
        frontier_size_by_hop.append(len(frontier))
        next_frontier_scores: dict[str, float] = {}
        scanned_this_hop = 0
        new_candidates_this_hop = 0
        for entity_name in sorted(frontier):
            for rid in store.adj.get(entity_name, []):
                scanned_this_hop += 1
                rel0 = store.relations[rid]
                if rid not in visited_relations:
                    visited_relations.add(rid)
                    candidates[rid] = score_relation_candidate(rel0, q_terms, seed_scores, hop)
                    new_candidates_this_hop += 1
                other = rel0.tgt if rel0.src == entity_name else rel0.src
                if other not in visited_entities:
                    base = seed_scores.get(entity_name, 0.0)
                    rel_signal = overlap(q_terms, rel0.term_set)
                    next_frontier_scores[other] = max(
                        next_frontier_scores.get(other, 0.0),
                        0.7 * rel_signal + 0.3 * base,
                    )
        ranked_next = sorted(next_frontier_scores.items(), key=lambda x: (-x[1], x[0]))[:frontier_cap]
        frontier = {name for name, _ in ranked_next}
        visited_entities.update(frontier)
        scanned_relations_by_hop.append(scanned_this_hop)
        candidate_relations_by_hop.append(new_candidates_this_hop)
        next_frontier_size_by_hop.append(len(frontier))
        visited_entities_by_hop.append(len(visited_entities))
        if not frontier:
            break

    ranked = sorted(candidates.values(), key=lambda r: (r.hop, -r.score, r.src, r.tgt, r.rid))
    stats = {
        "expanded_hops": len(scanned_relations_by_hop),
        "accepted_hops": len(scanned_relations_by_hop),
        "stop_hop": len(scanned_relations_by_hop),
        "stop_reason": "max_hops" if len(scanned_relations_by_hop) >= fixed_hops else "empty_frontier",
        "visited_entities_count": len(visited_entities),
        "visited_entities_by_hop": visited_entities_by_hop,
        "frontier_size_by_hop": frontier_size_by_hop,
        "next_frontier_size_by_hop": next_frontier_size_by_hop,
        "scanned_relations_count": sum(scanned_relations_by_hop),
        "scanned_relations_by_hop": scanned_relations_by_hop,
        "candidate_relations_by_hop": candidate_relations_by_hop,
        "hop_trace": [],
    }
    return ranked, stats


def build_adaptive_hop_relation_candidates(
    store: KGStore,
    seeds: list[str],
    seed_scores: dict[str, float],
    query: str,
    max_hops: int,
    frontier_cap: int,
    tau: float,
    delta: float,
    patience: int,
    min_steps: int,
) -> tuple[list[Relation], dict[str, Any]]:
    q_terms = terms(query)
    visited_relations: set[str] = set()
    visited_entities: set[str] = set(seeds)
    frontier: set[str] = set(seeds)
    retained_candidates: dict[str, Relation] = {}
    all_candidates: dict[str, Relation] = {}
    seen_terms: set[str] = set()
    rho_history: list[float] = []
    low_streak = 0
    stop_reason = "max_hops"
    stop_hop = 0
    accepted_hops = 0

    frontier_size_by_hop: list[int] = []
    next_frontier_size_by_hop: list[int] = []
    scanned_relations_by_hop: list[int] = []
    candidate_relations_by_hop: list[int] = []
    accepted_relations_by_hop: list[int] = []
    visited_entities_by_hop: list[int] = []
    hop_trace: list[dict[str, Any]] = []
    hop_snr_latency = 0.0

    for hop in range(1, max_hops + 1):
        stop_hop = hop
        frontier_size_by_hop.append(len(frontier))
        next_frontier_scores: dict[str, float] = {}
        hop_relations: list[Relation] = []
        hop_terms: set[str] = set()
        scanned_this_hop = 0

        for entity_name in sorted(frontier):
            for rid in store.adj.get(entity_name, []):
                scanned_this_hop += 1
                rel0 = store.relations[rid]
                if rid not in visited_relations:
                    visited_relations.add(rid)
                    rel = score_relation_candidate(rel0, q_terms, seed_scores, hop)
                    all_candidates[rid] = rel
                    hop_relations.append(rel)
                    hop_terms.update(rel.term_set)
                other = rel0.tgt if rel0.src == entity_name else rel0.src
                if other not in visited_entities:
                    base = seed_scores.get(entity_name, 0.0)
                    rel_signal = overlap(q_terms, rel0.term_set)
                    next_frontier_scores[other] = max(
                        next_frontier_scores.get(other, 0.0),
                        0.7 * rel_signal + 0.3 * base,
                    )

        snr_start = time.time()
        top_scores = sorted((rel.score for rel in hop_relations), reverse=True)[:8]
        relation_signal = sum(top_scores) / len(top_scores) if top_scores else 0.0
        frontier_signal = 0.0
        if next_frontier_scores:
            top_frontier = sorted(next_frontier_scores.values(), reverse=True)[:8]
            frontier_signal = sum(top_frontier) / len(top_frontier)
        chunk_ids = {cid for rel in hop_relations for cid in rel.chunk_ids if cid in store.chunks}
        chunk_query_signal = max((overlap(q_terms, store.chunks[cid].term_set) for cid in chunk_ids), default=0.0)
        hop_score = min(1.0, 0.65 * relation_signal + 0.20 * frontier_signal + 0.15 * chunk_query_signal)
        novelty = 1.0 - jaccard(seen_terms, hop_terms) if seen_terms else 1.0
        state = snr_state(hop_score, rho_history, novelty, tau, delta)
        hop_snr_latency += time.time() - snr_start

        keep_hop = bool(hop_relations) and not state["low"]
        if keep_hop:
            accepted_hops += 1
            for rel in hop_relations:
                retained_candidates[rel.rid] = rel
            seen_terms.update(hop_terms)
            # Cumulative-skip variant: kept hops do not clear low_streak.
            # Stop is based on total skipped low-utility hops after min_steps.
        elif hop >= min_steps:
            low_streak += 1
        rho_history.append(state["rho"])

        ranked_next = sorted(next_frontier_scores.items(), key=lambda x: (-x[1], x[0]))[:frontier_cap]
        frontier = {name for name, _ in ranked_next}
        visited_entities.update(frontier)

        scanned_relations_by_hop.append(scanned_this_hop)
        candidate_relations_by_hop.append(len(hop_relations))
        accepted_relations_by_hop.append(len(hop_relations) if keep_hop else 0)
        next_frontier_size_by_hop.append(len(frontier))
        visited_entities_by_hop.append(len(visited_entities))
        should_stop = hop >= min_steps and low_streak >= max(1, patience)
        hop_trace.append({
            "hop": hop,
            "frontier_size": frontier_size_by_hop[-1],
            "next_frontier_size": len(frontier),
            "scanned_relations": scanned_this_hop,
            "candidate_relations": len(hop_relations),
            "accepted_relations": len(hop_relations) if keep_hop else 0,
            "candidate_chunks": len(chunk_ids),
            "relation_signal": relation_signal,
            "frontier_signal": frontier_signal,
            "chunk_query_signal": chunk_query_signal,
            "hop_score": hop_score,
            "novelty": novelty,
            "rho": state["rho"],
            "relative_drop": state["relative_drop"],
            "low_absolute": state["low_absolute"],
            "low_relative": state["low_relative"],
            "keep_hop": keep_hop,
            "low_streak": low_streak,
            "stop": should_stop,
        })
        if should_stop:
            stop_reason = "hop_snr_patience"
            break
        if not frontier:
            stop_reason = "empty_frontier"
            break

    if not retained_candidates and all_candidates:
        best = max(all_candidates.values(), key=lambda r: (r.score, -r.hop, r.rid))
        retained_candidates[best.rid] = best
        stop_reason = stop_reason + "+fallback_best_relation"

    ranked = sorted(retained_candidates.values(), key=lambda r: (r.hop, -r.score, r.src, r.tgt, r.rid))
    stats = {
        "expanded_hops": len(scanned_relations_by_hop),
        "accepted_hops": accepted_hops,
        "stop_hop": stop_hop,
        "stop_reason": stop_reason,
        "visited_entities_count": len(visited_entities),
        "visited_entities_by_hop": visited_entities_by_hop,
        "frontier_size_by_hop": frontier_size_by_hop,
        "next_frontier_size_by_hop": next_frontier_size_by_hop,
        "scanned_relations_count": sum(scanned_relations_by_hop),
        "scanned_relations_by_hop": scanned_relations_by_hop,
        "candidate_relations_by_hop": candidate_relations_by_hop,
        "accepted_relations_by_hop": accepted_relations_by_hop,
        "hop_trace": hop_trace,
        "hop_snr_latency_seconds": hop_snr_latency,
    }
    return ranked, stats


def snr_state(score: float, previous_scores: list[float], novelty: float, tau: float, delta: float) -> dict[str, Any]:
    signal = max(0.0, min(1.0, 0.75 * score + 0.25 * novelty))
    redundancy_noise = 1.0 - max(0.0, min(1.0, novelty))
    noise = max(0.0, min(1.0, 0.65 * (1.0 - signal) + 0.35 * redundancy_noise))
    rho = signal / (noise + 1e-6)
    prev_best = max(previous_scores) if previous_scores else None
    low_absolute = rho < tau
    # LightRAG-aligned semantics: delta is tolerated relative SNR drop.
    # Larger delta is more permissive. Example: delta=0.95 means the current
    # SNR may drop by up to 95% from the best previous SNR before relative stop.
    if prev_best is not None and prev_best > 1e-12:
        relative_drop = max(0.0, (prev_best - rho) / prev_best)
        low_relative = relative_drop > delta
    else:
        relative_drop = 0.0
        low_relative = False
    return {
        "signal": signal,
        "noise": noise,
        "rho": rho,
        "relative_drop": relative_drop,
        "low_absolute": low_absolute,
        "low_relative": low_relative,
        "low": low_absolute or low_relative,
    }


def adaptive_select_relations(
    relations: list[Relation],
    relation_top_k: int,
    tau: float,
    delta: float,
    patience: int,
    min_steps: int,
    min_relations: int,
) -> tuple[list[Relation], list[dict[str, Any]]]:
    selected: list[Relation] = []
    trace: list[dict[str, Any]] = []
    seen_terms: set[str] = set()
    rho_history: list[float] = []
    low_streak = 0

    for idx, rel in enumerate(relations, start=1):
        novelty = 1.0 - jaccard(seen_terms, rel.term_set) if seen_terms else 1.0
        state = snr_state(rel.score, rho_history, novelty, tau, delta)
        force_min = len(selected) < min_relations
        keep = force_min or not state["low"]
        if keep:
            selected.append(rel)
            seen_terms.update(rel.term_set)
            low_streak = 0
        elif idx >= min_steps:
            low_streak += 1
        rho_history.append(state["rho"])
        trace.append({
            "rank": idx,
            "relation_id": rel.rid,
            "src": rel.src,
            "tgt": rel.tgt,
            "hop": rel.hop,
            "score": rel.score,
            "novelty": novelty,
            "rho": state["rho"],
            "low_absolute": state["low_absolute"],
            "low_relative": state["low_relative"],
            "keep": keep,
            "low_streak": low_streak,
        })
        if len(selected) >= relation_top_k:
            break
        if idx >= min_steps and low_streak >= patience:
            trace[-1]["stop_reason"] = "relation_snr_patience"
            break
    return selected[:relation_top_k], trace


def fixed_select_relations(relations: list[Relation], relation_top_k: int) -> tuple[list[Relation], list[dict[str, Any]]]:
    selected = relations[:relation_top_k]
    trace = [
        {
            "rank": i,
            "relation_id": r.rid,
            "src": r.src,
            "tgt": r.tgt,
            "hop": r.hop,
            "score": r.score,
            "keep": True,
        }
        for i, r in enumerate(selected, start=1)
    ]
    return selected, trace


def rank_chunk_candidates(store: KGStore, query: str, relations: list[Relation], chunk_scan_k: int) -> tuple[list[Chunk], dict[str, Any]]:
    q_terms = terms(query)
    rel_by_id = {r.rid: r for r in relations}
    chunk_support: dict[str, list[Relation]] = defaultdict(list)
    chunks_by_hop: dict[int, set[str]] = defaultdict(set)
    for rel in relations:
        for cid in rel.chunk_ids:
            if cid in store.chunks:
                chunk_support[cid].append(rel)
                chunks_by_hop[rel.hop].add(cid)

    ranked: list[Chunk] = []
    for cid, supporting in chunk_support.items():
        base = store.chunks[cid]
        relation_signal = max((r.score for r in supporting), default=0.0)
        support_count = min(1.0, len(supporting) / 5.0)
        query_signal = overlap(q_terms, base.term_set)
        score = min(1.0, 0.50 * relation_signal + 0.35 * query_signal + 0.15 * support_count)
        ranked.append(Chunk(
            cid=base.cid,
            content=base.content,
            tokens=base.tokens,
            term_set=base.term_set,
            score=score,
            support_relations=[r.rid for r in supporting if r.rid in rel_by_id],
        ))
    ranked.sort(key=lambda c: (-c.score, c.cid))
    stats = {
        "candidate_chunks_before_topk": len(ranked),
        "candidate_chunks_by_hop": {str(hop): len(cids) for hop, cids in sorted(chunks_by_hop.items())},
    }
    return ranked[:chunk_scan_k], stats


def adaptive_select_chunks(
    chunks: list[Chunk],
    chunk_top_k: int,
    tau: float,
    delta: float,
    patience: int,
    min_steps: int,
    min_chunks: int,
    chunk_utility_floor: float,
) -> tuple[list[Chunk], list[dict[str, Any]]]:
    selected: list[Chunk] = []
    trace: list[dict[str, Any]] = []
    seen_terms: set[str] = set()
    rho_history: list[float] = []
    low_streak = 0

    for idx, chunk in enumerate(chunks, start=1):
        novelty = 1.0 - jaccard(seen_terms, chunk.term_set) if seen_terms else 1.0
        state = snr_state(chunk.score, rho_history, novelty, tau, delta)
        utility = state["signal"] / (state["signal"] + state["noise"] + 1e-6)
        force_min = len(selected) < min_chunks
        keep = force_min or (utility >= chunk_utility_floor and not state["low"])
        if keep:
            selected.append(chunk)
            seen_terms.update(chunk.term_set)
            low_streak = 0
        elif idx >= min_steps:
            low_streak += 1
        rho_history.append(state["rho"])
        trace.append({
            "rank": idx,
            "chunk_id": chunk.cid,
            "score": chunk.score,
            "novelty": novelty,
            "rho": state["rho"],
            "utility": utility,
            "low_absolute": state["low_absolute"],
            "low_relative": state["low_relative"],
            "keep": keep,
            "low_streak": low_streak,
            "support_relations": chunk.support_relations or [],
        })
        if len(selected) >= chunk_top_k:
            break
        if idx >= min_steps and low_streak >= patience:
            trace[-1]["stop_reason"] = "chunk_snr_patience"
            break
    return selected[:chunk_top_k], trace


def fixed_select_chunks(chunks: list[Chunk], chunk_top_k: int) -> tuple[list[Chunk], list[dict[str, Any]]]:
    selected = chunks[:chunk_top_k]
    trace = [
        {
            "rank": i,
            "chunk_id": c.cid,
            "score": c.score,
            "keep": True,
            "support_relations": c.support_relations or [],
        }
        for i, c in enumerate(selected, start=1)
    ]
    return selected, trace


def select_entities_for_context(
    store: KGStore,
    seeds: list[str],
    seed_scores: dict[str, float],
    relations: list[Relation],
    entity_top_k: int,
) -> list[Entity]:
    names: set[str] = set(seeds)
    for rel in relations:
        names.add(rel.src)
        names.add(rel.tgt)
    scored = []
    for name in names:
        ent = store.entities.get(name)
        if not ent:
            continue
        support = seed_scores.get(name, 0.0)
        degree = len(store.adj.get(name, []))
        score = support + min(0.25, degree / 100.0)
        scored.append((score, name, ent))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [ent for _, _, ent in scored[:entity_top_k]]


def retrieve_context(store: KGStore, question: str, args: argparse.Namespace) -> dict[str, Any]:
    start = time.time()
    seeds, seed_scores = select_seed_entities(store, question, args.seed_top_k)

    expansion_start = time.time()
    if args.mode == "adaptive_snr":
        relation_candidates, expansion_stats = build_adaptive_hop_relation_candidates(
            store=store,
            seeds=seeds,
            seed_scores=seed_scores,
            query=question,
            max_hops=args.fixed_hops,
            frontier_cap=args.frontier_cap,
            tau=args.snr_tau,
            delta=args.snr_delta,
            patience=args.snr_stop_patience,
            min_steps=args.snr_min_steps,
        )
        adaptive_policy = "online_hop_stop_no_relation_or_chunk_snr_pruning"
    else:
        relation_candidates, expansion_stats = build_fixed_hop_relation_candidates(
            store=store,
            seeds=seeds,
            seed_scores=seed_scores,
            query=question,
            fixed_hops=args.fixed_hops,
            frontier_cap=args.frontier_cap,
        )
        adaptive_policy = "fixed_k_hop_no_adaptive_stop"
    expansion_latency = time.time() - expansion_start

    relation_pack_start = time.time()
    relation_scan = relation_candidates[: args.relation_scan_k]
    selected_relations, relation_trace = fixed_select_relations(relation_scan, args.relation_top_k)
    relation_packing_latency = time.time() - relation_pack_start

    chunk_pack_start = time.time()
    chunk_candidates, chunk_stats = rank_chunk_candidates(store, question, selected_relations, args.chunk_scan_k)
    selected_chunks, chunk_trace = fixed_select_chunks(chunk_candidates, args.chunk_top_k)
    if not selected_chunks and chunk_candidates:
        selected_chunks = chunk_candidates[:1]
        chunk_trace.append({"fallback": "min_chunk_fallback", "selected": [c.cid for c in selected_chunks]})
    chunk_packing_latency = time.time() - chunk_pack_start

    selected_entities = select_entities_for_context(
        store, seeds, seed_scores, selected_relations, args.entity_top_k
    )
    elapsed = time.time() - start
    return {
        "seed_entities": seeds,
        "relation_candidates_count": len(relation_candidates),
        "chunk_candidates_count": len(chunk_candidates),
        "candidate_chunks_before_topk": chunk_stats.get("candidate_chunks_before_topk", len(chunk_candidates)),
        "candidate_chunks_by_hop": chunk_stats.get("candidate_chunks_by_hop", {}),
        "entities": selected_entities,
        "relations": selected_relations,
        "chunks": selected_chunks,
        "expanded_hops": expansion_stats.get("expanded_hops", 0),
        "accepted_hops": expansion_stats.get("accepted_hops", 0),
        "stop_hop": expansion_stats.get("stop_hop", 0),
        "stop_reason": expansion_stats.get("stop_reason", "unknown"),
        "visited_entities_count": expansion_stats.get("visited_entities_count", len(seeds)),
        "visited_entities_by_hop": expansion_stats.get("visited_entities_by_hop", []),
        "frontier_size_by_hop": expansion_stats.get("frontier_size_by_hop", []),
        "next_frontier_size_by_hop": expansion_stats.get("next_frontier_size_by_hop", []),
        "scanned_relations_count": expansion_stats.get("scanned_relations_count", 0),
        "scanned_relations_by_hop": expansion_stats.get("scanned_relations_by_hop", []),
        "candidate_relations_by_hop": expansion_stats.get("candidate_relations_by_hop", []),
        "accepted_relations_by_hop": expansion_stats.get("accepted_relations_by_hop", []),
        "expansion_latency_seconds": expansion_latency,
        "hop_snr_latency_seconds": expansion_stats.get("hop_snr_latency_seconds", 0.0),
        "relation_packing_latency_seconds": relation_packing_latency,
        "chunk_packing_latency_seconds": chunk_packing_latency,
        "trace": {
            "mode": args.mode,
            "adaptive_policy": adaptive_policy,
            "default_order_preserved": True,
            "default_relation_order_key": "hop_then_score",
            "fixed_hops": args.fixed_hops,
            "seed_entities": seeds,
            "hop_trace": expansion_stats.get("hop_trace", []),
            "relation_trace": relation_trace,
            "chunk_trace": chunk_trace,
        },
        "retrieval_latency_seconds": elapsed,
    }


def build_context_text(result: dict[str, Any]) -> tuple[str, list[str]]:
    entities: list[Entity] = result["entities"]
    relations: list[Relation] = result["relations"]
    chunks: list[Chunk] = result["chunks"]

    entity_lines = ["id,entity,description"]
    for i, ent in enumerate(entities):
        desc = ent.content.replace("\n", " ").replace(SEP, "; ")[:700]
        entity_lines.append(f"{i},{ent.name},{desc}")

    relation_lines = ["id,source,target,description"]
    for i, rel in enumerate(relations):
        desc = rel.content.replace("\n", " ").replace("\t", " | ").replace(SEP, "; ")[:900]
        relation_lines.append(f"{i},{rel.src},{rel.tgt},{desc}")

    chunk_items = []
    chunk_lines = []
    for i, chunk in enumerate(chunks):
        text = chunk.content.strip()
        chunk_items.append(f"{i}: {text}")
        chunk_lines.append(f"[{i}] {text}")

    context = "\n".join([
        "-----Entities-----",
        "\n".join(entity_lines),
        "-----Relations-----",
        "\n".join(relation_lines),
        "-----Sources-----",
        "\n\n".join(chunk_lines),
    ])
    return context, chunk_items


def build_prompt(question: str, context: str) -> list[dict[str, str]]:
    system = (
        "Generate direct and concise answers based strictly on the provided Knowledge Base. "
        "If the answer is unknown, respond with \"I don't know\"."
    )
    user = f"Knowledge Base:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def read_api_keys(args: argparse.Namespace) -> list[str]:
    keys = []
    if args.llm_api_key:
        keys.append(args.llm_api_key)
    for env_name in ["LLM_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY"]:
        value = os.environ.get(env_name)
        if value:
            keys.append(value)
    if args.api_key_file:
        p = Path(args.api_key_file)
        if p.exists():
            keys.extend([line.strip() for line in p.read_text().splitlines() if line.strip()])
    return list(dict.fromkeys(keys))


def call_llm(messages: list[dict[str, str]], args: argparse.Namespace, api_key: str) -> str:
    base = args.llm_base_url.rstrip("/")
    url = base if base.endswith("/chat/completions") else base + "/chat/completions"
    payload = {
        "model": args.llm_model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": args.max_answer_tokens,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=args.llm_timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"].get("content", "").strip()


def load_questions(path: Path, start_index: int, limit: int | None) -> list[dict[str, Any]]:
    data = json.loads(path.read_text())
    if not isinstance(data, list):
        raise ValueError(f"Question file must be a JSON list: {path}")
    end = None if limit is None else start_index + limit
    return data[start_index:end]


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone fixed-hop GraphRAG runner")
    parser.add_argument("--mode", choices=["fixed", "adaptive_snr"], default="fixed")
    parser.add_argument("--workspace", required=True, help="Path to a prebuilt KG workspace containing vdb_entities.json, vdb_relationships.json, and kv_store_text_chunks.json")
    parser.add_argument("--questions", required=True, help="Path to question JSON file")
    parser.add_argument("--output_root", default="results/fixed_hop_graphrag")
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--source", default="Medical")
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")

    parser.add_argument("--fixed_hops", type=int, default=3)
    parser.add_argument("--seed_top_k", type=int, default=8)
    parser.add_argument("--frontier_cap", type=int, default=128)
    parser.add_argument("--relation_scan_k", type=int, default=64)
    parser.add_argument("--relation_top_k", type=int, default=64)
    parser.add_argument("--chunk_scan_k", type=int, default=16)
    parser.add_argument("--chunk_top_k", type=int, default=8)
    parser.add_argument("--entity_top_k", type=int, default=64)

    parser.add_argument("--snr_tau", type=float, default=0.20)
    parser.add_argument("--snr_delta", type=float, default=0.65)
    parser.add_argument("--snr_stop_patience", type=int, default=2)
    parser.add_argument("--snr_min_steps", type=int, default=2)
    parser.add_argument("--snr_min_relations", type=int, default=1)
    parser.add_argument("--snr_min_chunks", type=int, default=1)
    parser.add_argument("--chunk_utility_floor", type=float, default=0.30)

    parser.add_argument("--no_llm", action="store_true")
    parser.add_argument("--llm_model", default=os.environ.get("LLM_MODEL", "deepseek-v4-flash"))
    parser.add_argument("--llm_base_url", default=os.environ.get("LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or os.environ.get("DEEPSEEK_BASE_URL") or "https://dashscope.aliyuncs.com/compatible-mode/v1")
    parser.add_argument("--llm_api_key", default=None)
    parser.add_argument("--api_key_file", default=os.environ.get("LLM_API_KEY_FILE"))
    parser.add_argument("--max_answer_tokens", type=int, default=512)
    parser.add_argument("--llm_timeout", type=int, default=120)

    args = parser.parse_args()
    run_name = args.run_name or f"{args.mode}_h{args.fixed_hops}"
    out_dir = Path(args.output_root) / run_name / args.source
    pred_path = out_dir / f"predictions_{args.source}.json"
    metrics_path = out_dir / f"query_metrics_{args.source}.json"
    trace_path = out_dir / f"retrieval_trace_{args.source}.json"
    config_path = out_dir / "run_config.json"

    store = KGStore(Path(args.workspace))
    store.load()
    questions = load_questions(Path(args.questions), args.start_index, args.limit)

    predictions: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    done_ids: set[str] = set()
    if args.resume and pred_path.exists():
        predictions = json.loads(pred_path.read_text())
        done_ids = {str(item.get("id")) for item in predictions}
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text())
        if trace_path.exists():
            traces = json.loads(trace_path.read_text())

    api_keys = read_api_keys(args)
    if not args.no_llm and not api_keys:
        raise RuntimeError("No LLM API key found. Set LLM_API_KEY or pass --api_key_file/--llm_api_key, or use --no_llm.")

    save_json(config_path, vars(args) | {"run_name": run_name})

    for local_idx, item in enumerate(questions, start=1):
        qid = str(item.get("id", f"{args.source}-{args.start_index + local_idx - 1}"))
        if qid in done_ids:
            continue
        question = str(item.get("question", ""))
        total_start = time.time()
        result = retrieve_context(store, question, args)
        context_build_start = time.time()
        context_text, context_items = build_context_text(result)
        context_build_latency = time.time() - context_build_start
        gen_start = time.time()
        llm_error = None
        if args.no_llm:
            answer = ""
        else:
            key = api_keys[(len(predictions) + len(metrics)) % len(api_keys)]
            try:
                answer = call_llm(build_prompt(question, context_text), args, key)
            except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError) as exc:
                llm_error = repr(exc)
                answer = "I don't know"
        generation_latency = time.time() - gen_start
        total_latency = time.time() - total_start

        prediction = {
            "id": qid,
            "question": question,
            "source": item.get("source", args.source),
            "context": context_items,
            "evidence": item.get("evidence", ""),
            "question_type": item.get("question_type", ""),
            "generated_answer": answer,
            "ground_truth": item.get("answer", ""),
        }
        metric = {
            "id": qid,
            "question": question,
            "mode": args.mode,
            "fixed_hops": args.fixed_hops,
            "retrieval_latency_seconds": result["retrieval_latency_seconds"],
            "expansion_latency_seconds": result.get("expansion_latency_seconds", 0.0),
            "hop_snr_latency_seconds": result.get("hop_snr_latency_seconds", 0.0),
            "relation_packing_latency_seconds": result.get("relation_packing_latency_seconds", 0.0),
            "chunk_packing_latency_seconds": result.get("chunk_packing_latency_seconds", 0.0),
            "context_build_latency_seconds": context_build_latency,
            "generation_latency_seconds": generation_latency,
            "total_latency_seconds": total_latency,
            "num_seed_entities": len(result["seed_entities"]),
            "expanded_hops": result.get("expanded_hops", 0),
            "accepted_hops": result.get("accepted_hops", 0),
            "stop_hop": result.get("stop_hop", 0),
            "stop_reason": result.get("stop_reason", "unknown"),
            "visited_entities_count": result.get("visited_entities_count", len(result["seed_entities"])),
            "visited_entities_by_hop": result.get("visited_entities_by_hop", []),
            "frontier_size_by_hop": result.get("frontier_size_by_hop", []),
            "next_frontier_size_by_hop": result.get("next_frontier_size_by_hop", []),
            "scanned_relations_count": result.get("scanned_relations_count", 0),
            "scanned_relations_by_hop": result.get("scanned_relations_by_hop", []),
            "candidate_relations_by_hop": result.get("candidate_relations_by_hop", []),
            "accepted_relations_by_hop": result.get("accepted_relations_by_hop", []),
            "candidate_chunks_before_topk": result.get("candidate_chunks_before_topk", result["chunk_candidates_count"]),
            "candidate_chunks_by_hop": result.get("candidate_chunks_by_hop", {}),
            "num_relation_candidates": result["relation_candidates_count"],
            "num_chunk_candidates": result["chunk_candidates_count"],
            "num_entities": len(result["entities"]),
            "num_relations": len(result["relations"]),
            "num_chunks": len(result["chunks"]),
            "full_context_tokens": rough_tokens(context_text),
            "chunk_context_tokens": sum(rough_tokens(c.content) for c in result["chunks"]),
            "llm_error": llm_error,
        }
        trace = {
            "id": qid,
            "question": question,
            **result["trace"],
            "selected_entities": [e.name for e in result["entities"]],
            "selected_relations": [r.rid for r in result["relations"]],
            "selected_chunks": [c.cid for c in result["chunks"]],
        }
        predictions.append(prediction)
        metrics.append(metric)
        traces.append(trace)
        save_json(pred_path, predictions)
        save_json(metrics_path, metrics)
        save_json(trace_path, traces)
        print(
            f"Answered {len(predictions)}/{len(questions)} id={qid} "
            f"retrieval={metric['retrieval_latency_seconds']:.2f}s generation={generation_latency:.2f}s "
            f"relations={metric['num_relations']} chunks={metric['num_chunks']} tokens={metric['full_context_tokens']}",
            flush=True,
        )

    if metrics:
        summary = {
            "count": len(metrics),
            "mode": args.mode,
            "fixed_hops": args.fixed_hops,
            "avg_full_context_tokens": sum(m["full_context_tokens"] for m in metrics) / len(metrics),
            "avg_chunk_context_tokens": sum(m["chunk_context_tokens"] for m in metrics) / len(metrics),
            "avg_entities": sum(m["num_entities"] for m in metrics) / len(metrics),
            "avg_relations": sum(m["num_relations"] for m in metrics) / len(metrics),
            "avg_chunks": sum(m["num_chunks"] for m in metrics) / len(metrics),
            "avg_expanded_hops": sum(m.get("expanded_hops", 0) for m in metrics) / len(metrics),
            "avg_accepted_hops": sum(m.get("accepted_hops", 0) for m in metrics) / len(metrics),
            "avg_visited_entities_count": sum(m.get("visited_entities_count", 0) for m in metrics) / len(metrics),
            "avg_scanned_relations_count": sum(m.get("scanned_relations_count", 0) for m in metrics) / len(metrics),
            "avg_candidate_chunks_before_topk": sum(m.get("candidate_chunks_before_topk", 0) for m in metrics) / len(metrics),
            "avg_retrieval_latency_seconds": sum(m["retrieval_latency_seconds"] for m in metrics) / len(metrics),
            "avg_expansion_latency_seconds": sum(m.get("expansion_latency_seconds", 0.0) for m in metrics) / len(metrics),
            "avg_hop_snr_latency_seconds": sum(m.get("hop_snr_latency_seconds", 0.0) for m in metrics) / len(metrics),
            "avg_relation_packing_latency_seconds": sum(m.get("relation_packing_latency_seconds", 0.0) for m in metrics) / len(metrics),
            "avg_chunk_packing_latency_seconds": sum(m.get("chunk_packing_latency_seconds", 0.0) for m in metrics) / len(metrics),
            "avg_context_build_latency_seconds": sum(m.get("context_build_latency_seconds", 0.0) for m in metrics) / len(metrics),
            "avg_generation_latency_seconds": sum(m["generation_latency_seconds"] for m in metrics) / len(metrics),
            "avg_total_latency_seconds": sum(m["total_latency_seconds"] for m in metrics) / len(metrics),
            "zero_context_count": sum(1 for m in metrics if m["num_chunks"] == 0 and m["num_relations"] == 0),
        }
        save_json(out_dir / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
