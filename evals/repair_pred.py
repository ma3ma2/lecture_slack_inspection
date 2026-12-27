#!/usr/bin/env python3
"""既存の pred.jsonl の `label` を、予測（is_violation）から作り直す。

なぜ必要か:
    `eval_report.py` は **pred の `label`** を「予測」として読む。
    一方 `run_baseline.py` の初期版は、そこに gold のラベルを書き込んでいた。
    そのため採点が「正解 vs 正解」になり、全て 100% という無意味な結果が出た。
    モデルをもう一度呼ばずに直せるので、実行済みの pred はこれで repair する。

使い方:
    python evals/repair_pred.py --pred reports/pred_bedrock_all.jsonl --out reports/pred_bedrock_all_fixed.jsonl
    # 上書きしたい場合
    python evals/repair_pred.py --pred reports/pred_bedrock_all.jsonl --in-place
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                sys.exit(f"{path}:{i} JSON が壊れています: {e}")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out")
    ap.add_argument("--in-place", action="store_true")
    args = ap.parse_args()

    src = Path(args.pred)
    rows = load(src)

    fixed = 0
    for r in rows:
        if "is_violation" not in r:
            print("ERROR: is_violation が無い行があります。この方法では直せません", file=sys.stderr)
            return 2
        new_label = 1 if r.get("is_violation") else 0
        if r.get("label") != new_label:
            fixed += 1
        r["label"] = new_label

    dst = src if args.in_place else Path(args.out or src.with_name(src.stem + "_fixed.jsonl"))
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    pos = sum(1 for r in rows if r["label"] == 1)
    print(f"{len(rows)}件を処理: label を貼り替えた件数 {fixed}")
    print(f"  予測が違反: {pos}件 / 正常: {len(rows) - pos}件")
    print(f"  書き出し: {dst}")
    if fixed == 0:
        print("  注意: 1件も変わっていません。すでに repair 済みか、label が予測と一致しています")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
