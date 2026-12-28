#!/usr/bin/env python3
"""追加データ(PJT04_追加データ.json) → 評価ハーネス用 gold.jsonl に変換する。

追加データは list[dict] で、項目は提供CSVと同じ12列:
  id, scenario_id, language, text, is_violation, violating_article,
  category, length, intent, degree, noise, note

使い方:
  python evals/adapt_extra.py --src <PJT04_追加データ.json> --out data/eval/extra16.jsonl \
      --dev data/eval/dev.jsonl --holdout data/eval/holdout.jsonl

- --dev / --holdout を渡すと id と scenario_id の重複を検査し、1件でもあれば
  **出力を書かずに**終了コード 1 で止まる（既存データと混ざると未知データの評価にならない）。
  dev / holdout から読むのは id と scenario_id だけ
- 表示は件数・言語分布・ラベル数だけ。投稿の本文は表示しない
- 出力は本文を含むのでローカル専用（data/eval/ は .gitignore 済み。commit しない）
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from adapt_dataset import convert, write_jsonl


def load_keys(path: str) -> tuple[set[str], set[str]]:
    """gold 形式の jsonl から id と scenario_id の集合だけを返す（空の scenario_id は除く）。"""
    ids, scenario_ids = set(), set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            ids.add(str(r["id"]))
            if r.get("scenario_id"):
                scenario_ids.add(str(r["scenario_id"]))
    return ids, scenario_ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev", help="重複を検査する dev の gold.jsonl")
    ap.add_argument("--holdout", help="重複を検査する holdout の gold.jsonl")
    a = ap.parse_args()

    with open(a.src, encoding="utf-8-sig") as f:
        raw = json.load(f)
    if not isinstance(raw, list) or not raw:
        raise SystemExit(f"{a.src} が空か、list ではありません")
    rows = [convert(r) for r in raw]

    ids = {str(r["id"]) for r in rows}
    scenario_ids = {str(r["scenario_id"]) for r in rows if r["scenario_id"]}
    dup_total = len(rows) - len(ids)
    print(f"追加データ内の id の重複: {dup_total} 件")
    for name, path in (("dev", a.dev), ("holdout", a.holdout)):
        if not path:
            continue
        other_ids, other_scenario_ids = load_keys(path)
        n_id, n_scenario = len(ids & other_ids), len(scenario_ids & other_scenario_ids)
        print(f"{name} との重複: id {n_id} 件 / scenario_id {n_scenario} 件")
        dup_total += n_id + n_scenario
    if dup_total:
        raise SystemExit("ERROR: 重複があるため中止しました（出力は書いていません）")

    write_jsonl(Path(a.out), rows)

    per_lang = Counter(r["lang"] for r in rows)
    per_viol = Counter(r["label"] for r in rows)
    print(f"wrote {a.out}: {len(rows)} 件 / {len(scenario_ids)} シナリオ")
    print(f"  言語: {dict(sorted(per_lang.items()))}")
    print(f"  違反 {per_viol[1]} / 正常 {per_viol[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
