#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, re, string
from pathlib import Path
from collections import Counter
from typing import Any

ARTICLES = {'a', 'an', 'the'}

def normalize_answer(s: Any) -> str:
    s = '' if s is None else str(s)
    s = s.lower()
    s = ''.join(ch for ch in s if ch not in set(string.punctuation))
    s = ' '.join(w for w in s.split() if w not in ARTICLES)
    return ' '.join(s.split())

def f1_score(prediction: Any, ground_truth: Any) -> tuple[float, float, float]:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens and not gold_tokens:
        return 1.0, 1.0, 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0, 0.0, 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0, 0.0, 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return f1, precision, recall

def exact_match(prediction: Any, ground_truth: Any) -> float:
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))

def best_against_gold(prediction: Any, gold: Any) -> tuple[float, float, float, float]:
    if isinstance(gold, list):
        golds = gold
    else:
        golds = [gold]
    best = (0.0, 0.0, 0.0, 0.0)
    for g in golds:
        em = exact_match(prediction, g)
        f1, p, r = f1_score(prediction, g)
        cand = (em, f1, p, r)
        if cand[1] > best[1] or (cand[1] == best[1] and cand[0] > best[0]):
            best = cand
    return best

def eval_file(path: Path) -> dict[str, Any]:
    rows = json.loads(path.read_text(encoding='utf-8'))
    details = []
    sums = {'em':0.0,'f1':0.0,'precision':0.0,'recall':0.0}
    empty = 0
    for row in rows:
        pred = row.get('generated_answer', row.get('answer', ''))
        gold = row.get('ground_truth', row.get('answer', row.get('gold_answer', '')))
        if not str(pred or '').strip():
            empty += 1
        em, f1, p, r = best_against_gold(pred, gold)
        sums['em'] += em; sums['f1'] += f1; sums['precision'] += p; sums['recall'] += r
        details.append({
            'id': row.get('id'),
            'em': em,
            'f1': f1,
            'precision': p,
            'recall': r,
            'generated_answer': pred,
            'ground_truth': gold,
        })
    n = len(rows)
    summary = {k: (v/n if n else 0.0) for k,v in sums.items()}
    summary.update({'evaluated_samples': n, 'empty_predictions': empty})
    return {'benchmark_summary': summary, 'details': details}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_file', required=True)
    ap.add_argument('--output_file', required=True)
    args = ap.parse_args()
    out = eval_file(Path(args.data_file))
    out_path = Path(args.output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(out['benchmark_summary'], ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
