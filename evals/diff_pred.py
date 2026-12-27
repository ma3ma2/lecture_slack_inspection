#!/usr/bin/env python3
"""2つの pred.jsonl を比べ、**どの投稿がどちらに転んだか**を出す。

eval_report.py が出すのは「率の差分」で、n=41 の言語別では ±1件 = ±4.3pt になり
差が誤差に埋もれる。1施策1計測で「効いた／効かなかった」を言うには、
件数レベルで「どのケースが動いたか」を見る必要がある。そのためのスクリプト。

出すもの:
  1. 遷移の集計（見逃しに悪化 / 見逃しから改善 / 誤検知が増加 / 誤検知が解消 …）
  2. 言語別の遷移件数
  3. 実際に転んだケースの一覧（id・言語・シナリオ・難易度・条文）

本文と判定理由は出さない（集計とメタ情報のみ）。

使い方:
  python evals/diff_pred.py --gold data/eval/dev.jsonl \
      --before reports/pred_bedrock_all.jsonl \
      --after  reports/pred_dev_exp1.jsonl \
      --out reports/diff_exp1.md
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from math import comb
from pathlib import Path


def mcnemar_exact(b: int, c: int) -> float:
    """McNemar の正確検定（両側）。b=改善件数, c=悪化件数。

    同じ投稿に対する2つの判定を比べる場面の正しい検定。片方にしか動かなければ
    件数が少なくても p が小さくなる（比率の差の検定とは挙動が違う）。
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1))
    return min(1.0, 2 * tail / (2 ** n))


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def label_of(row: dict | None) -> int | None:
    if row is None:
        return None
    return 1 if row.get("label") else 0


def classify(gold: int, before: int, after: int) -> str:
    if gold == 1:
        if before == 1 and after == 1:
            return "検知を維持"
        if before == 1 and after == 0:
            return "検知 → 見逃し（悪化）"
        if before == 0 and after == 1:
            return "見逃し → 検知（改善）"
        return "見逃しを維持"
    if before == 0 and after == 0:
        return "正常を維持"
    if before == 0 and after == 1:
        return "正常 → 誤検知（悪化）"
    if before == 1 and after == 0:
        return "誤検知 → 正常（改善）"
    return "誤検知を維持"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--before", required=True, help="比較の基準（改善前）")
    ap.add_argument("--after", required=True, help="比較の対象（改善後）")
    ap.add_argument("--out")
    args = ap.parse_args()

    gold = load(Path(args.gold))
    before = {str(r["id"]): r for r in load(Path(args.before))}
    after = {str(r["id"]): r for r in load(Path(args.after))}

    rows = []
    skipped = 0
    for g in gold:
        gid = str(g["id"])
        b = label_of(before.get(gid))
        a = label_of(after.get(gid))
        if b is None or a is None:
            skipped += 1
            continue
        gl = int(g["label"])
        rows.append({
            "id": gid,
            "lang": g.get("lang", ""),
            "scenario": g.get("scenario_id", ""),
            "degree": g.get("degree") or "(不明)",
            "gold": gl,
            "before": b,
            "after": a,
            "gold_article": (g.get("article") or ""),
            "after_article": (after[gid].get("article_id") or ""),
            "transition": classify(gl, b, a),
        })

    order = [
        "見逃し → 検知（改善）",
        "検知 → 見逃し（悪化）",
        "誤検知 → 正常（改善）",
        "正常 → 誤検知（悪化）",
        "検知を維持",
        "見逃しを維持",
        "正常を維持",
        "誤検知を維持",
    ]
    total = Counter(r["transition"] for r in rows)
    changed = [r for r in rows if r["before"] != r["after"]]

    by_lang: dict[str, Counter] = defaultdict(Counter)
    for r in changed:
        by_lang[r["lang"]][r["transition"]] += 1

    improved = total["見逃し → 検知（改善）"] + total["誤検知 → 正常（改善）"]
    worsened = total["検知 → 見逃し（悪化）"] + total["正常 → 誤検知（悪化）"]

    lines = ["# 2つの予測の差分", ""]
    lines += [
        "| 項目 | 件数 |", "|---|---|",
        f"| 比較対象 | {len(rows)}件 |",
        f"| ラベルが変わった件数 | **{len(changed)}件** |",
        f"| うち改善（見逃し解消 / 誤検知解消） | **{improved}件** |",
        f"| うち悪化（新たな見逃し / 新たな誤検知） | **{worsened}件** |",
    ]
    if skipped:
        lines.append(f"| 片方に存在せず比較できない件数 | {skipped}件 |")
    lines.append("")

    lines += ["## 遷移の内訳", "", "| 遷移 | 件数 |", "|---|---|"]
    for key in order:
        if total[key]:
            lines.append(f"| {key} | {total[key]} |")
    lines.append("")

    # McNemar の正確検定: 同じデータに対する2つの判定を比べる正しい検定。
    # 「改善 b 件 / 悪化 c 件」の偏りだけを見る（両側・二項分布）。
    det_b = total["見逃し → 検知（改善）"]
    det_c = total["検知 → 見逃し（悪化）"]
    fp_b = total["誤検知 → 正常（改善）"]
    fp_c = total["正常 → 誤検知（悪化）"]
    p_det = mcnemar_exact(det_b, det_c)
    p_fp = mcnemar_exact(fp_b, fp_c)

    def verdict(p: float, worse: bool) -> str:
        if p >= 0.05:
            return "有意差なし（誤差の範囲）"
        return "悪化が有意" if worse else "改善が有意"

    lines += [
        "## 検定（McNemar の正確検定・両側）",
        "",
        "| 対象 | 改善 | 悪化 | p値 | 判定 |",
        "|---|---|---|---|---|",
        f"| 見逃し（検知率） | {det_b} | {det_c} | {p_det:.3f} | {verdict(p_det, det_c > det_b)} |",
        f"| 誤検知（適合率） | {fp_b} | {fp_c} | {p_fp:.3f} | {verdict(p_fp, fp_c > fp_b)} |",
        "",
        "同じ投稿に対する2つの判定の比較なので、比率の差ではなく**動いた件数の偏り**で検定する"
        "（McNemar）。有意水準は 0.05。片側しか動かなければ件数が少なくても有意になりやすい。",
        "",
    ]

    short = {
        "見逃し → 検知（改善）": "見逃し解消",
        "検知 → 見逃し（悪化）": "見逃し発生",
        "誤検知 → 正常（改善）": "誤検知解消",
        "正常 → 誤検知（悪化）": "誤検知発生",
        "検知を維持": "検知維持",
        "見逃しを維持": "見逃し維持",
        "正常を維持": "正常維持",
        "誤検知を維持": "誤検知維持",
    }
    lines += ["## 動いた件数（言語別）", ""]
    if not changed:
        lines.append("ラベルが変わった投稿はありません。")
    else:
        cols = [k for k in order if k in ("見逃し → 検知（改善）", "検知 → 見逃し（悪化）",
                                          "誤検知 → 正常（改善）", "正常 → 誤検知（悪化）")]
        lines.append("| 言語 | 転んだ件数 | " + " | ".join(short[c] for c in cols) + " |")
        lines.append("|---|---|" + "---|" * len(cols))
        for l in sorted(by_lang):
            cnt = by_lang[l]
            n = sum(cnt.values())
            lines.append(
                f"| {l} | {n} | " + " | ".join(str(cnt[c]) for c in cols) + " |"
            )
    lines.append("")

    lines += ["## 転んだケースの一覧", ""]
    if changed:
        lines += [
            "| id | 言語 | シナリオ | 難易度 | 変化 | 判定後の条文 |",
            "|---|---|---|---|---|---|",
        ]
        for r in sorted(changed, key=lambda x: (x["transition"], x["lang"], x["id"])):
            art = r["after_article"] or r["gold_article"] or "—"
            lines.append(
                f"| {r['id']} | {r['lang']} | {r['scenario']} | {r['degree']} | "
                f"{r['transition']} | {art} |"
            )
    else:
        lines.append("（該当なし）")

    text = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"書き出し: {args.out}")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
