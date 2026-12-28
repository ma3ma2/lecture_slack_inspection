#!/usr/bin/env python3
"""提供データセット(eval_posts.csv) → 評価ハーネス用 gold.jsonl に変換する。

提供CSVの列: id, scenario_id, language, text, is_violation, violating_article,
            category, length, intent, degree, noise, note

使い方:
  # 全体
  python eval/adapt_dataset.py --csv data/eval/eval_posts.csv --out data/eval/gold.jsonl

  # 開発用/評価用に分割（シナリオ単位。言語をまたいだリークを防ぐ）
  python eval/adapt_dataset.py --csv data/eval/eval_posts.csv \
      --out data/eval/gold.jsonl --split-dir data/eval --dev-ratio 0.7 --seed 20261226

重要: 分割は「scenario_id 単位」で行う。投稿ID単位で分けると、同じシナリオが
日本語でdev・英語でholdoutに入り、実質リークする（言語差の評価が壊れる）。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

TRUE_VALUES = {"true", "t", "1", "yes", "y"}


def is_true(v: str) -> bool:
    return str(v).strip().lower() in TRUE_VALUES


def bucket(scenario_id: str, seed: str) -> int:
    """scenario_id + seed から 0-99 の安定した値を得る（実行のたびに変わらない）。"""
    h = hashlib.sha256(f"{seed}:{scenario_id}".encode()).hexdigest()
    return int(h[:8], 16) % 100


def convert(row: dict) -> dict:
    return {
        "id": row["id"],
        "lang": row["language"],
        # 判定を実行するために本文が必要（gold はローカル専用。公開しない）
        "text": row.get("text", ""),
        "label": 1 if is_true(row["is_violation"]) else 0,
        "scenario_id": row.get("scenario_id") or "",
        "article": (row.get("violating_article") or "").strip() or None,
        "category": row.get("category") or "",
        "degree": row.get("degree") or "",
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split-dir", help="dev/holdout に分割して書き出すディレクトリ")
    ap.add_argument("--dev-ratio", type=float, default=0.7)
    ap.add_argument("--seed", default="20261226")
    a = ap.parse_args()

    with open(a.csv, encoding="utf-8-sig", newline="") as f:
        raw = list(csv.DictReader(f))
    if not raw:
        raise SystemExit(f"{a.csv} が空です")
    rows = [convert(r) for r in raw]

    write_jsonl(Path(a.out), rows)

    per_lang = Counter(r["lang"] for r in rows)
    per_viol = Counter(r["label"] for r in rows)
    print(f"wrote {a.out}: {len(rows)} 件")
    print(f"  言語: {dict(sorted(per_lang.items()))}")
    print(f"  違反 {per_viol[1]} / 正常 {per_viol[0]}")

    if a.split_dir:
        dev, hold = [], []
        by_scenario = defaultdict(list)
        for r in rows:
            by_scenario[r["scenario_id"]].append(r)
        cut = int(round(a.dev_ratio * 100))
        for sid, items in by_scenario.items():
            (dev if bucket(sid, a.seed) < cut else hold).extend(items)
        out = Path(a.split_dir)
        write_jsonl(out / "dev.jsonl", dev)
        write_jsonl(out / "holdout.jsonl", hold)
        print(f"  split(seed={a.seed}, シナリオ単位): dev {len(dev)} 件 / holdout {len(hold)} 件")
        for name, part in (("dev", dev), ("holdout", hold)):
            c = Counter((r["lang"], r["label"]) for r in part)
            langs = sorted({r["lang"] for r in part})
            print(f"  {name}: {len({r['scenario_id'] for r in part})} シナリオ / "
                  f"違反 {sum(1 for r in part if r['label'] == 1)} 件 / 言語 {langs}")
        # リーク検査: 同一シナリオが両方に入っていないか
        overlap = {r["scenario_id"] for r in dev} & {r["scenario_id"] for r in hold}
        print(f"  リーク検査: 重複シナリオ {len(overlap)} 件 "
              f"{'OK' if not overlap else '⚠️ 分割ロジックを確認'}")


if __name__ == "__main__":
    main()
