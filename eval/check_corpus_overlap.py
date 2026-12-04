#!/usr/bin/env python3
"""Round 6: does the held-out evaluation document also appear in the
continuation training corpus? For each doc_id in an eval set, reassemble its
source text from rag/chunks.jsonl and test whether any 8-word shingle of it
is an exact substring of the continuation corpus (data/processed/corpus/train.txt).
Text is lowercased and whitespace-collapsed before shingling; shingle
membership is tested via hash (equivalent to exact string matching, no
false positives in practice at this corpus size).

Usage: python eval/check_corpus_overlap.py
"""
import json
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CORPUS_TXT = ROOT / "data" / "processed" / "corpus" / "train.txt"
SHINGLE_SIZE = 8

EVAL_SETS = [
    ("comparison_eval_set.jsonl", "Round 1 (comparison_eval_set)"),
    ("fresh_test_set.jsonl", "Round 2 (fresh_test_set)"),
    ("fresh_test_set_v2.jsonl", "Round 4 (fresh_test_set_v2)"),
]


def normalize(text):
    return re.sub(r"\s+", " ", text.lower()).strip()


def shingle_hashes(words, n=SHINGLE_SIZE):
    return {hash(" ".join(words[i : i + n])) for i in range(len(words) - n + 1)}


def main():
    doc_text = {}
    for jf in RAW_DIR.glob("*/*.jsonl"):
        for line in open(jf):
            row = json.loads(line)
            doc_text[row["id"]] = normalize(row["text"])
    print(f"raw source docs loaded: {len(doc_text)}")

    t0 = time.time()
    corpus_words = normalize(open(CORPUS_TXT).read()).split(" ")
    print(f"corpus: {len(corpus_words)} words, loaded in {time.time()-t0:.1f}s")

    t0 = time.time()
    corpus_shingles = shingle_hashes(corpus_words)
    print(f"corpus: {len(corpus_shingles)} unique {SHINGLE_SIZE}-word shingle "
          f"hashes, built in {time.time()-t0:.1f}s")

    for fname, label in EVAL_SETS:
        rows = [json.loads(l) for l in open(ROOT / "eval" / fname)]
        leaked = 0
        for row in rows:
            text = doc_text.get(row["doc_id"])
            if not text:
                print(f"  [missing from chunks.jsonl] {row['doc_id']}")
                continue
            words = text.split(" ")
            if len(words) < SHINGLE_SIZE:
                continue
            doc_shingles = shingle_hashes(words)
            if doc_shingles & corpus_shingles:
                leaked += 1
        print(f"{label}: {leaked}/{len(rows)} documents have at least one "
              f"{SHINGLE_SIZE}-word shingle present in the continuation corpus")


if __name__ == "__main__":
    main()
