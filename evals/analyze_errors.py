#!/usr/bin/env python3
"""誤りの内訳を出す（どこで見逃し、どこで誤検知しているか）。

eval_report.py が「言語別の率」を出すのに対し、こちらは
**どの種類の問題で失敗しているか**を見るためのもの。改善の当たり所を決めるのに使う。

出すもの:
  1. 全体の混同行列
  2. 難易度（degree）別の検知率・誤検知率
  3. シナリオ系統（W/S/X）別
  4. 言語別
  5. **条文一致率**（違反と判定できた投稿のうち、条文IDも当たった割合）
  6. 見逃し（FN）・誤検知（FP）の一覧（本文は出さない）

使い方:
  python evals/analyze_errors.py --gold data/eval/gold.jsonl --pred reports/pred_bedrock_all.jsonl --out reports/errors_bedrock.md

注意: 出力には id・言語・シナリオ・条文だけを載せる（本文は出さない）。
       この md は集計結果なので公開してよいが、pred.jsonl 自体は公開しない。
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def norm_article(v) -> str:
    return (v or "").strip().lower()


def rate(k: int, n: int) -> str:
    return "—" if n == 0 else f"{k / n * 100:.1f}%"


def group_stats(rows: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = defaultdict(lambda: {"n": 0, "pos": 0, "tp": 0, "fn": 0, "fp": 0, "neg": 0, "tn": 0})
    for r in rows:
        g = out[r["group"]]
        g["n"] += 1
        if r["gold"] == 1:
            g["pos"] += 1
            if r["pred"] == 1:
                g["tp"] += 1
            else:
                g["fn"] += 1
        else:
            g["neg"] += 1
            if r["pred"] == 1:
                g["fp"] += 1
            else:
                g["tn"] += 1
    return dict(out)


def table(title: str, groups: dict[str, dict]) -> list[str]:
    lines = [f"## {title}", "", "| 区分 | n | 違反 | 見逃し | 検知率 | 誤検知 | 誤検知率 |", "|---|---|---|---|---|---|---|"]
    for key in sorted(groups):
        g = groups[key]
        lines.append(
            f"| {key} | {g['n']} | {g['pos']} | {g['fn']} | {rate(g['tp'], g['pos'])} | "
            f"{g['fp']} | {rate(g['fp'], g['neg'])} |"
        )
    return lines


def scenario_group(scenario_id: str) -> str:
    sid = (scenario_id or "").strip()
    if not sid:
        return "(不明)"
    head = sid[0].upper()
    return head if head in ("W", "S", "X") else "(その他)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out")
    ap.add_argument("--max-list", type=int, default=40, help="一覧に出す最大件数")
    args = ap.parse_args()

    gold = load(Path(args.gold))
    pred = {str(r["id"]): r for r in load(Path(args.pred))}

    rows = []
    for g in gold:
        p = pred.get(str(g["id"]))
        rows.append({
            "id": g["id"],
            "lang": g.get("lang", ""),
            "scenario": g.get("scenario_id", ""),
            "degree": g.get("degree") or "(不明)",
            "gold": int(g["label"]),
            "gold_article": norm_article(g.get("article")),
            "pred": int(p["label"]) if p else 0,
            "pred_article": norm_article(p.get("article_id")) if p else "",
            "missing": p is None,
        })

    for r in rows:
        r["group"] = r["degree"]
    by_degree = group_stats(rows)
    for r in rows:
        r["group"] = scenario_group(r["scenario"])
    by_scenario = group_stats(rows)
    for r in rows:
        r["group"] = r["lang"]
    by_lang = group_stats(rows)

    tp_rows = [r for r in rows if r["gold"] == 1 and r["pred"] == 1]
    article_hit = [r for r in tp_rows if r["gold_article"] and r["pred_article"] == r["gold_article"]]
    article_judged = [r for r in tp_rows if r["gold_article"]]

    fn = [r for r in rows if r["gold"] == 1 and r["pred"] == 0]
    fp = [r for r in rows if r["gold"] == 0 and r["pred"] == 1]

    lines = ["# 誤りの内訳", ""]
    lines += [
        "| 指標 | 値 |", "|---|---|",
        f"| 全体 | {len(rows)}件 |",
        f"| 正解（違反） | {sum(r['gold'] for r in rows)}件 |",
        f"| 見逃し（FN） | **{len(fn)}件** |",
        f"| 誤検知（FP） | **{len(fp)}件** |",
        f"| 条文一致率（判定できた違反のうち） | {rate(len(article_hit), len(article_judged))}"
        f"（{len(article_hit)}/{len(article_judged)}） |",
        "",
    ]
    lines += table("難易度別", by_degree) + [""]
    lines += table("シナリオ系統別", by_scenario) + [""]
    lines += table("言語別", by_lang) + [""]

    lines += ["## 見逃し（FN）の一覧", "",
              "| id | 言語 | シナリオ | 難易度 | 正解の条文 |", "|---|---|---|---|---|"]
    for r in sorted(fn, key=lambda x: (x["lang"], x["id"]))[: args.max_list]:
        lines.append(f"| {r['id']} | {r['lang']} | {r['scenario']} | {r['degree']} | {r['gold_article'] or '—'} |")
    if len(fn) > args.max_list:
        lines.append(f"| … | | | | 他 {len(fn) - args.max_list}件 |")

    lines += ["", "## 誤検知（FP）の一覧", "",
              "| id | 言語 | シナリオ | 難易度 | 予測した条文 |", "|---|---|---|---|---|"]
    for r in sorted(fp, key=lambda x: (x["lang"], x["id"]))[: args.max_list]:
        lines.append(f"| {r['id']} | {r['lang']} | {r['scenario']} | {r['degree']} | {r['pred_article'] or '—'} |")
    if len(fp) > args.max_list:
        lines.append(f"| … | | | | 他 {len(fp) - args.max_list}件 |")

    text = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"書き出し: {args.out}")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
