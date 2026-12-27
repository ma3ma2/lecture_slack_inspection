#!/usr/bin/env python3
"""見逃し（FN）・誤検知（FP）だけを再実行して、判定の「構造」を出す。

**既定は伏字モード**（理由文を出さない）。同意書の「投稿本文をAIツールに渡さない」を
守るため、長い文字列は自動で `<str len=N>` に置き換える。出力はそのまま貼ってよい。

全文を見たいときだけ `--show-reason` を付ける（その出力はローカル専用・貼らない）。

出すもの（伏字モード）:
  - 判定: is_violation / article_id / confidence / method
  - reason の**文字数**と、reason に現れた**条文IDだけ**（例: course-8-ii）
  - その他のフィールド（長い文字列は伏字）
  - 候補条文（あれば）

使い方:
  # 見逃しの構造を見る（出力をそのまま貼れる）
  python evals/dump_reason.py --gold data/eval/dev.jsonl --fn-from reports/pred_bedrock_all.jsonl --out reports/reasons_fn.txt

  # 誤検知
  python evals/dump_reason.py --gold data/eval/dev.jsonl --fp-from reports/pred_bedrock_all.jsonl --out reports/reasons_fp.txt

  # 理由文の全文（ローカル専用・貼らない）
  python evals/dump_reason.py --gold data/eval/dev.jsonl --ids W15-ar --show-reason

  # API を叩かず対象だけ確認
  python evals/dump_reason.py --gold data/eval/dev.jsonl --fn-from reports/pred_bedrock_all.jsonl --dry-run

前提: AWS_PROFILE を設定し、aws sso login 済みであること。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "evals" / "promptfoo"))

# reason に現れる条文IDを拾う（条文名なので貼って問題ない）
ARTICLE_RE = re.compile(
    r"(?:course|community|edu|reg)-\d+(?:-[ivx]+)?|\b\d{1,2}-[ivx]+\b"
)

# 伏字にする文字列の長さ（これより長い文字列は中身を出さない）
REDACT_OVER = 80


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pick_ids(args, gold: list[dict]) -> list[str]:
    if args.ids:
        return [s.strip() for s in args.ids.split(",") if s.strip()]
    src = args.fn_from or args.fp_from
    pred = {str(r["id"]): r for r in load(Path(src))}
    want_violation = bool(args.fn_from)
    ids = []
    for g in gold:
        p = pred.get(str(g["id"]))
        if p is None:
            continue
        if int(g["label"]) == (1 if p.get("label") else 0):
            continue
        if want_violation and int(g["label"]) == 1:
            ids.append(str(g["id"]))
        if (not want_violation) and int(g["label"]) == 0:
            ids.append(str(g["id"]))
    return ids


def sanitize(v, show: bool):
    """長い文字列を伏字にする。show=True ならそのまま返す。"""
    if show:
        return v
    if isinstance(v, str):
        return v if len(v) <= REDACT_OVER else f"<str len={len(v)}>"
    if isinstance(v, list):
        return [sanitize(x, show) for x in v]
    if isinstance(v, dict):
        return {k: sanitize(x, show) for k, x in v.items()}
    return v


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--fn-from")
    ap.add_argument("--fp-from")
    ap.add_argument("--ids")
    ap.add_argument("--mode", default="bedrock")
    ap.add_argument("--out")
    ap.add_argument("--show-reason", action="store_true",
                    help="理由文の全文を出す（ローカル専用・チャットに貼らない）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not (args.fn_from or args.fp_from or args.ids):
        print("--fn-from / --fp-from / --ids のいずれかを指定してください")
        return 2

    gold = load(Path(args.gold))
    by_id = {str(g["id"]): g for g in gold}
    ids = pick_ids(args, gold)
    if not ids:
        print("対象がありません")
        return 1

    print(f"対象 {len(ids)}件  mode={args.mode}  dry_run={args.dry_run}  show_reason={args.show_reason}")
    for i, gid in enumerate(ids, 1):
        g = by_id.get(gid, {})
        print(
            f"  {i:2d}. {gid:12s} lang={g.get('lang', '?'):8s} "
            f"scenario={g.get('scenario_id', '?'):6s} "
            f"degree={g.get('degree', '?'):10s} gold_article={g.get('article') or '-'}"
        )
    if args.dry_run:
        print("\n--dry-run のため API は呼んでいません。")
        return 0

    import harness  # noqa: E402

    vd = harness.vd
    model = harness.MODELS[args.mode]
    det_mode = "luna" if args.mode == "bedrock" else args.mode
    client = harness._bedrock_client() if args.mode == "bedrock" else harness.get_client()

    header = [
        f"# 判定の構造ダンプ（伏字モード={'OFF' if args.show_reason else 'ON'}）",
        "",
        f"生成: {time.strftime('%Y-%m-%d %H:%M:%S')}  mode={args.mode}  model={model}  対象 {len(ids)}件",
        "",
    ]
    lines = list(header)
    total_cost = 0.0
    t0 = time.time()

    for i, gid in enumerate(ids, 1):
        g = by_id[gid]
        harness._tl.calls = []
        det = vd.ViolationDetector(openai_client=client, judge_model=model, detection_mode=det_mode)
        res = det.detect(g["text"])
        calls = list(harness._tl.calls)
        cost = harness.cost_of(calls)
        total_cost += cost

        fields = dict(vars(res)) if hasattr(res, "__dict__") else {}
        reason = str(fields.get("reason") or "")
        arts = sorted(set(ARTICLE_RE.findall(reason)))

        lines.append(
            f"## [{i}/{len(ids)}] {gid}  lang={g.get('lang')}  scenario={g.get('scenario_id')}  "
            f"degree={g.get('degree')}  gold_article={g.get('article') or '-'}"
        )
        lines.append(
            f"- 判定: is_violation={fields.get('is_violation')}  "
            f"article_id={fields.get('article_id') or '-'}  "
            f"confidence={fields.get('confidence')}  method={fields.get('method')}"
        )
        lines.append(f"- reason: len={len(reason)}  条文ID_in_reason={arts or '[]'}")
        if args.show_reason:
            lines.append(f"- reason全文: {reason.replace(chr(10), ' ')[:2000]}")

        other = {k: v for k, v in fields.items()
                 if k not in ("reason", "is_violation", "article_id", "confidence", "method")}
        if other:
            lines.append(f"- その他: {sanitize(other, args.show_reason)}")

        # 呼び出しの内訳（回数とトークンだけ。内容は出さない）
        brief = [{"api": c.get("api"), "in": c.get("in"), "out": c.get("out")} for c in calls]
        lines.append(f"- 呼び出し: {brief}")
        lines.append("")
        print(f"  {i}/{len(ids)} {gid} 判定={fields.get('is_violation')}  ${total_cost:.4f}")

    lines.append(f"合計コスト: ${total_cost:.4f}  所要 {time.time() - t0:.0f}s")
    text = "\n".join(lines) + "\n"

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"\n書き出し: {args.out}")

    # 画面にも出す（伏字モードならそのまま貼れる）
    print("\n" + text)
    print(f"合計 ${total_cost:.4f} / {len(ids)}件")
    if args.show_reason:
        print("注意: 理由文の全文を含む。この出力はチャットに貼らないこと。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
