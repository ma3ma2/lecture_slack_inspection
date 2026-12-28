#!/usr/bin/env python3
"""率と件数を併記した集計表を出す（言語別の TP/FN/FP/TN）。

発注書の「評価データセットのREADME」は、率だけでなく**件数の併記**を求めている。
n が小さく、1件の違いで率が大きく動くため。

eval_report.py は率と n を出すが、言語別の TP/FN/FP/TN までは出さない。
このスクリプトはそこを補う。**API は呼ばない**（既存の pred を読むだけ）。

使い方:
  python evals/counts_report.py --gold data/eval/dev.jsonl \
      --pred reports/pred_dev_verify2.jsonl --name verify2 --out reports/counts_verify2.md
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

ORDER = ["ar", "en", "fr", "ja", "mixed", "sw", "zh"]


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pct(num: int, den: int) -> str:
    return f"{num / den * 100:.1f}%" if den else "—"


def ratio(num: int, den: int) -> str:
    return f"{pct(num, den)} ({num}/{den})" if den else "—"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--out")
    args = ap.parse_args()

    gold = load_jsonl(Path(args.gold))
    pred = {str(r["id"]): r for r in load_jsonl(Path(args.pred))}

    agg: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fn": 0, "fp": 0, "tn": 0})
    missing = 0
    for g in gold:
        gid = str(g["id"])
        p = pred.get(gid)
        if p is None:
            missing += 1
            continue
        lang = str(g.get("lang") or "?")
        y = int(g["label"])
        yhat = int(p.get("label") or 0)
        if y and yhat:
            k = "tp"
        elif y:
            k = "fn"
        elif yhat:
            k = "fp"
        else:
            k = "tn"
        agg[lang][k] += 1
        agg["ALL"][k] += 1

    langs = [l for l in ORDER if l in agg] + sorted(
        l for l in agg if l not in ORDER and l != "ALL"
    )

    lines = [
        f"# 件数つき集計{f' ({args.name})' if args.name else ''}",
        "",
        f"対象 {len(gold)}件 / pred に無い id: {missing}件",
        "",
        "| 言語 | 全体 | 違反 | 正常 | 検知(TP) | 見逃し(FN) | 誤検知(FP) | 正常判定(TN) | 再現率 | 誤検知率 | 適合率 | F1 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    def row(label: str, c: dict[str, int]) -> str:
        tp, fn, fp, tn = c["tp"], c["fn"], c["fp"], c["tn"]
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        return (
            f"| {label} | {tp + fn + fp + tn} | {tp + fn} | {tn + fp} | {tp} | {fn} | {fp} | {tn} | "
            f"{ratio(tp, tp + fn)} | {ratio(fp, tn + fp)} | {ratio(tp, tp + fp)} | {f1:.3f} |"
        )

    for l in langs:
        lines.append(row(l, agg[l]))
    lines.append(row("**全体**", agg["ALL"]))

    text = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"書き出し: {args.out}")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
