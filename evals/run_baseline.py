#!/usr/bin/env python3
"""gold.jsonl を本番の判定コード（harness.detect）に流し、pred.jsonl を作る。

**このファイルと pred.jsonl はローカル専用**（同意書: データの派生物を公開しない）。
公開リポジトリには置かないこと。

使い方:
  # 少数で動作確認（最初はこれをやる）
  python eval/run_baseline.py --gold data/eval/gold_dev.jsonl --out reports/pred_bedrock_smoke.jsonl --limit 5

  # 本番の計測（追記式なので、途中で止めても再開できる）
  python eval/run_baseline.py --gold data/eval/gold_dev.jsonl --out reports/pred_bedrock.jsonl

  # 途中から再開する（--resume は既に out にある id を飛ばす）
  python eval/run_baseline.py --gold data/eval/gold_dev.jsonl --out reports/pred_bedrock.jsonl --resume

前提:
  - AWS_PROFILE を設定し、aws sso login 済みであること
  - gold.jsonl に "text" が入っていること（adapt_dataset.py が出力する）
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "evals" / "promptfoo"))

import harness  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    try:
        return {r["id"] for r in load_jsonl(path) if r.get("id")}
    except Exception:
        return set()


def summarise(r: dict) -> dict:
    """保存する形。本文や判定理由は残さない（派生物を最小にする）。"""
    calls = [
        {
            "api": c.get("api"),
            "model": c.get("model"),
            "in": c.get("in"),
            "out": c.get("out"),
            "sec": c.get("sec"),
        }
        for c in (r.get("calls") or [])
    ]
    return {
        "id": None,  # 呼び出し側で埋める
        "is_violation": r.get("is_violation"),
        "article_id": r.get("article_id"),
        "error": r.get("error"),
        "method": r.get("method"),
        "latency_sec": r.get("latency_sec"),
        "cost_usd": r.get("cost_usd"),
        "calls": calls,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="bedrock")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sleep", type=float, default=0.0, help="1件ごとの待ち時間（秒）")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    gold = load_jsonl(Path(args.gold))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    skip = done_ids(out_path) if args.resume else set()
    targets = [g for g in gold if g["id"] not in skip]
    if args.limit:
        targets = targets[: args.limit]

    missing_text = [g["id"] for g in targets if not g.get("text")]
    if missing_text:
        print(f"ERROR: text が無い行があります（{len(missing_text)}件）: {missing_text[:5]}")
        print("       adapt_dataset.py で変換し直してください（text を含める版）")
        return 2

    print(f"対象 {len(targets)}件（skip {len(skip)}件）  mode={args.mode}  out={out_path}")
    errors = 0
    total_cost = 0.0
    t_start = time.time()

    with out_path.open("a", encoding="utf-8") as f:
        for i, g in enumerate(targets, 1):
            r = harness.detect(g["text"], mode=args.mode)
            rec = summarise(r)
            rec["id"] = g["id"]
            rec["lang"] = g.get("lang")
            # label は「予測」。gold のラベルをここに入れると、採点が正解と正解を比べて
            # 100% になる（実際にそのバグを踏んだ）。eval_report は pred["label"] を見る。
            rec["label"] = 1 if r.get("is_violation") else 0
            rec["gold_label"] = g.get("label")  # 目視確認用（採点には使われない）
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()

            total_cost += r.get("cost_usd") or 0.0
            if r.get("error"):
                errors += 1
            if i % 10 == 0 or i == len(targets):
                elapsed = time.time() - t_start
                eta = elapsed / i * (len(targets) - i)
                print(
                    f"  {i}/{len(targets)}  誤差{errors}件  "
                    f"累計${total_cost:.4f}  経過{elapsed:.0f}s  残り約{eta:.0f}s"
                )
            if args.sleep:
                time.sleep(args.sleep)

    print(f"完了: {len(targets)}件  エラー{errors}件  累計${total_cost:.4f}  → {out_path}")
    if errors:
        print("  エラーがある行は pred の error を見てください（判定は「違反でない」に倒れています）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
