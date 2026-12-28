#!/usr/bin/env python3
"""dev から言語で層化したサンプルを作る（OpenAI版との比較用）。

言語ごとの件数比を保って抜く（最大剰余方式）。偏った抜き方をすると
「OpenAI版との差」が言語の偏りとして出てしまうため。
--seed を固定しているので、同じコマンドなら同じサンプルが得られる。

使い方:
  python evals/sample_gold.py --gold data/eval/dev.jsonl --n 100 \
      --seed 0 --out data/eval/dev_sample100.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    gold = load_jsonl(Path(args.gold))
    if args.n > len(gold):
        print(f"n={args.n} が母集団 {len(gold)} を超えています")
        return 2

    groups: dict[str, list[dict]] = defaultdict(list)
    for g in gold:
        groups[str(g.get("lang") or "?")].append(g)

    total = len(gold)
    exact = {k: args.n * len(v) / total for k, v in groups.items()}
    quota = {k: int(v) for k, v in exact.items()}
    rest = args.n - sum(quota.values())
    for k in sorted(exact, key=lambda k: (-(exact[k] - quota[k]), k))[:rest]:
        quota[k] += 1

    rng = random.Random(args.seed)
    picked: list[dict] = []
    for k in sorted(groups):
        pool = sorted(groups[k], key=lambda x: str(x["id"]))
        picked.extend(rng.sample(pool, quota[k]))
    picked.sort(key=lambda x: str(x["id"]))

    print(f"母集団 {total}件 → サンプル {len(picked)}件  seed={args.seed}")
    print(f"  {'言語':8s} {'母集団':>6s} {'サンプル':>8s}")
    for k in sorted(groups):
        print(f"  {k:8s} {len(groups[k]):6d} {quota[k]:8d}")

    if args.dry_run:
        print("\n--dry-run のため書き出していません。")
        return 0

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for g in picked:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    print(f"\n書き出し: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
