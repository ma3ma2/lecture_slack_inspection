#!/usr/bin/env python3
"""PJT04 評価ハーネス (依存なし / Python 3.10+)

gold.jsonl  : {"id","lang","text","label"}          label: 1=違反, 0=問題なし
pred.jsonl  : {"id","label","cost_usd","latency_ms"}  text は入れない（公開リポジトリに置けるようにするため）

使い方:
  # 単体計測
  python eval/eval_report.py --gold data/eval/gold.jsonl \
      --pred reports/pred_baseline.jsonl --out reports/baseline.md --json reports/baseline.json

  # ベースラインとの比較（発注書の「取りこぼしを悪化させない」を機械判定）
  python eval/eval_report.py --gold data/eval/gold.jsonl \
      --pred reports/pred_candidate.jsonl --baseline-pred reports/pred_baseline.jsonl \
      --out reports/compare.md --json reports/compare.json --gate

終了コード: --gate 指定時、いずれかの言語で検知率がベースラインより下がったら 1
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

Z = 1.96  # 95%


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                sys.exit(f"{path}:{lineno} JSON が壊れています: {e}")
    return rows


def wilson(k: int, n: int) -> tuple[float, float, float]:
    """比率と Wilson 95% 信頼区間。n が小さいときの過大評価を防ぐ。"""
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + Z * Z / n
    center = (p + Z * Z / (2 * n)) / d
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return (p, max(0.0, center - half), min(1.0, center + half))


def score(gold: list[dict], pred: list[dict]) -> dict[str, dict]:
    """言語別に混同行列・コストを集計する。pred に無い id は「検知しなかった」扱い。"""
    pm = {str(r["id"]): r for r in pred}
    dup = len(pred) - len(pm)
    if dup:
        print(f"[warn] pred に重複 id が {dup} 件あります（後勝ち）", file=sys.stderr)

    per: dict[str, dict] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "n": 0, "missing": 0,
                 "cost": 0.0, "lat": 0.0, "lat_n": 0}
    )
    for g in gold:
        # "fr+en" のような混在は 1〜2 件しかなく、言語別の率として意味を持たない。
        # まとめて "mixed" として扱い、n を確保する。
        lang = "mixed" if "+" in g["lang"] else g["lang"]
        s = per[lang]
        s["n"] += 1
        p = pm.get(str(g["id"]))
        gl = int(g["label"])
        if p is None:
            s["missing"] += 1
            if gl == 1:
                s["fn"] += 1
            else:
                s["tn"] += 1
            continue
        if p.get("cost_usd") is not None:
            s["cost"] += float(p["cost_usd"])
        if p.get("latency_ms") is not None:
            s["lat"] += float(p["latency_ms"])
            s["lat_n"] += 1
        pl = int(p["label"])
        if gl == 1 and pl == 1:
            s["tp"] += 1
        elif gl == 0 and pl == 1:
            s["fp"] += 1
        elif gl == 1 and pl == 0:
            s["fn"] += 1
        else:
            s["tn"] += 1
    return dict(per)


def metrics(s: dict) -> dict:
    tp, fp, fn, tn = s["tp"], s["fp"], s["fn"], s["tn"]
    rec, rec_lo, rec_hi = wilson(tp, tp + fn)
    fpr, fpr_lo, fpr_hi = wilson(fp, fp + tn)
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    n = s["n"]
    return {
        "n": n, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "missing": s["missing"],
        "recall": rec, "recall_lo": rec_lo, "recall_hi": rec_hi,
        "fpr": fpr, "fpr_lo": fpr_lo, "fpr_hi": fpr_hi,
        "precision": prec, "f1": f1,
        "positives": tp + fn, "negatives": fp + tn,
        "cost_per_1k": (s["cost"] / n * 1000) if n else 0.0,
        "latency_ms": (s["lat"] / s["lat_n"]) if s["lat_n"] else 0.0,
    }


def aggregate(per: dict[str, dict]) -> tuple[dict, dict]:
    """micro（件数合算）と macro（言語平均）を返す。"""
    tot = {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "n": 0, "missing": 0,
           "cost": 0.0, "lat": 0.0, "lat_n": 0}
    for s in per.values():
        for k in tot:
            tot[k] += s[k]
    micro = metrics(tot)
    macro_src = {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "n": 0, "missing": 0,
                 "cost": 0.0, "lat": 0.0, "lat_n": 0}
    ms = [metrics(s) for s in per.values()]
    # 陽性（違反）が無い言語の再現率・適合率は定義できないので、平均から外す。
    pos_ms = [m for m in ms if m["positives"] > 0]
    neg_ms = [m for m in ms if m["negatives"] > 0]

    def _avg(items: list[dict], key: str) -> float:
        return sum(m[key] for m in items) / len(items) if items else 0.0

    macro = {
        "recall": _avg(pos_ms, "recall"),
        "precision": _avg(pos_ms, "precision"),
        "f1": _avg(pos_ms, "f1"),
        "fpr": _avg(neg_ms, "fpr"),
    }
    return micro, macro


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _show(value: float, denom: int, fmt: str = "pct") -> str:
    """分母が 0 の指標は「—」。0.0% と表示すると「全滅」に見えて誤解を招く。"""
    if denom == 0:
        return "—"
    return pct(value) if fmt == "pct" else f"{value:.3f}"


def row(label: str, m: dict, keyed: bool = True) -> str:
    pos, neg = m.get("positives", 0), m.get("negatives", 0)
    ci = f"{pct(m['recall_lo'])}–{pct(m['recall_hi'])}" if keyed and pos else "—"
    return (f"| {label} | {m['n']} | {_show(m['recall'], pos)} | {ci} | "
            f"{_show(m['fpr'], neg)} | {_show(m['precision'], pos)} | "
            f"{_show(m['f1'], pos, 'f3')} | {m['cost_per_1k']:.2f} |")


def build_single(name: str, per: dict, micro: dict, macro: dict) -> str:
    lines = [f"# 評価レポート: {name}", "",
             "| 言語 | n | 検知率 | 95%CI | 誤検知率 | 適合率 | F1 | コスト/1000件 |",
             "|---|---|---|---|---|---|---|---|"]
    for lang in sorted(per):
        lines.append(row(lang, metrics(per[lang])))
    lines.append(row("**micro（合算）**", micro, keyed=False))
    lines.append("| **macro（言語平均）** | — | "
                 f"{pct(macro['recall'])} | — | {pct(macro['fpr'])} | "
                 f"{pct(macro['precision'])} | {macro['f1']:.3f} | — |")
    missing = sum(s["missing"] for s in per.values())
    if missing:
        lines += ["", f"> ⚠️ 予測が無い id が {missing} 件あります（未検知として集計）。"]
    lines += ["", "**読み方**: 検知率 = 違反を見逃さなかった割合 / 誤検知率 = 問題ない投稿を"
              "誤って止めた割合。CI が重なる差は「誤差の範囲」として扱う。"]
    return "\n".join(lines) + "\n"


def build_compare(base_per: dict, cand_per: dict, tol: float) -> tuple[str, list[str]]:
    lines = ["# ベースライン比較", "",
             "| 言語 | n | 検知率 改善前 → 改善後 | Δ | 誤検知率 改善前 → 改善後 | Δ | コスト/1000件 前 → 後 | 判定 |",
             "|---|---|---|---|---|---|---|---|"]
    langs = sorted(set(base_per) | set(cand_per))
    problems = []
    for lang in langs:
        b = metrics(base_per.get(lang, {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "n": 0,
                                       "missing": 0, "cost": 0.0, "lat": 0.0, "lat_n": 0}))
        c = metrics(cand_per.get(lang, {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "n": 0,
                                       "missing": 0, "cost": 0.0, "lat": 0.0, "lat_n": 0}))
        d_rec = c["recall"] - b["recall"]
        d_fpr = c["fpr"] - b["fpr"]
        if d_rec < -tol:
            verdict = "❌ 検知率が悪化"
            problems.append(f"{lang}: 検知率 {pct(b['recall'])} → {pct(c['recall'])}")
        elif d_rec > 0.0 and d_fpr <= 0.0:
            verdict = "✅ 改善"
        elif d_rec >= -tol and d_fpr < 0.0:
            verdict = "✅ 誤検知削減"
        else:
            verdict = "— 変化なし"
        lines.append(
            f"| {lang} | {c['n']} | {pct(b['recall'])} → {pct(c['recall'])} | {d_rec * 100:+.1f}pt | "
            f"{pct(b['fpr'])} → {pct(c['fpr'])} | {d_fpr * 100:+.1f}pt | "
            f"{b['cost_per_1k']:.2f} → {c['cost_per_1k']:.2f} | {verdict} |"
        )
    lines += ["", f"許容する検知率の悪化幅: {tol * 100:.1f}pt（発注書は「悪化させない」なので 0 が原則）"]
    return "\n".join(lines) + "\n", problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--baseline-pred")
    ap.add_argument("--out")
    ap.add_argument("--json")
    ap.add_argument("--name", default="candidate")
    ap.add_argument("--tolerance", type=float, default=0.0, help="検知率の許容悪化幅 (0.02 = 2pt)")
    ap.add_argument("--gate", action="store_true", help="検知率が悪化したら exit 1")
    a = ap.parse_args()

    gold = load_jsonl(a.gold)
    pred = load_jsonl(a.pred)
    per = score(gold, pred)
    micro, macro = aggregate(per)

    report = build_single(a.name, per, micro, macro)
    payload = {"name": a.name, "per_language": {k: metrics(v) for k, v in per.items()},
               "micro": micro, "macro": macro}
    problems: list[str] = []

    if a.baseline_pred:
        bper = score(gold, load_jsonl(a.baseline_pred))
        cmp_md, problems = build_compare(bper, per, a.tolerance)
        report = report + "\n" + cmp_md
        payload["baseline"] = {k: metrics(v) for k, v in bper.items()}

    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(report, encoding="utf-8")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(report)
    if problems:
        print("[gate] 検知率が悪化:", *problems, sep="\n  ", file=sys.stderr)
        if a.gate:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
