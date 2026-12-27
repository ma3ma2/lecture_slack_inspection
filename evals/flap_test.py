#!/usr/bin/env python3
"""同じ投稿を同じ条件で N 回流し、判定が揺れるかを見る。

**なぜ必要か**:
  同一プロンプト・同一データでも、境界事例では判定が反転することがある（実測: W17-sw が
  12分で True/False に分かれた）。揺れるケースを「施策の効果」として数えると、
  実験の結論が水掛け論になる。まず**どのケースが信頼できるか**を確定させる。

**なぜ全件ではなく争点だけか**:
  見逃し(FN)と誤検知(FP)の十数件だけで十分。250件×3回は時間もコストも無駄。

使い方:
  # 見逃し＋誤検知を3回ずつ
  python evals/flap_test.py --gold data/eval/dev.jsonl --fn-from reports/pred_bedrock_all.jsonl --fp-from reports/pred_bedrock_all.jsonl --repeat 3 --out reports/flap.md

  # id 指定
  python evals/flap_test.py --gold data/eval/dev.jsonl --ids W17-sw,W18-en --repeat 5

  # 対象の確認だけ
  python evals/flap_test.py --gold data/eval/dev.jsonl --fn-from reports/pred_bedrock_all.jsonl --dry-run

前提: AWS_PROFILE を設定し、aws sso login 済みであること。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "evals" / "promptfoo"))


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pick_targets(args, gold: list[dict]) -> list[dict]:
    """{id, gold_label, kind} のリストを返す。kind は FN / FP / 指定。"""
    if args.ids:
        by = {str(g["id"]): g for g in gold}
        return [{"id": s.strip(), "gold": int(by[s.strip()]["label"]), "kind": "指定"}
                for s in args.ids.split(",") if s.strip() in by]

    out = []
    for src, kind, want in ((args.fn_from, "FN", 1), (args.fp_from, "FP", 0)):
        if not src:
            continue
        pred = {str(r["id"]): r for r in load(Path(src))}
        for g in gold:
            if int(g["label"]) != want:
                continue
            p = pred.get(str(g["id"]))
            if p is None:
                continue
            if (1 if p.get("label") else 0) == want:
                continue  # 正解しているものは対象外
            out.append({"id": str(g["id"]), "gold": int(g["label"]), "kind": kind})
    # 同じ id が FN と FP の両方に入ることはないが念のため重複除去
    seen, uniq = set(), []
    for t in out:
        if t["id"] in seen:
            continue
        seen.add(t["id"])
        uniq.append(t)
    return uniq


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--fn-from")
    ap.add_argument("--fp-from")
    ap.add_argument("--ids")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--mode", default="bedrock")
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not (args.fn_from or args.fp_from or args.ids):
        print("--fn-from / --fp-from / --ids のいずれかを指定してください")
        return 2

    gold = load(Path(args.gold))
    by_id = {str(g["id"]): g for g in gold}
    targets = pick_targets(args, gold)
    if not targets:
        print("対象がありません")
        return 1

    total_calls = len(targets) * args.repeat
    print(f"対象 {len(targets)}件 × {args.repeat}回 = {total_calls}回  mode={args.mode}  dry_run={args.dry_run}")
    for t in targets:
        g = by_id.get(t["id"], {})
        print(f"  {t['kind']:4s} {t['id']:12s} lang={g.get('lang','?'):8s} scenario={g.get('scenario_id','?')}")
    if args.dry_run:
        print("\n--dry-run のため API は呼んでいません。")
        return 0

    import harness  # noqa: E402

    t0 = time.time()
    total_cost = 0.0
    rows = []
    for t in targets:
        text = by_id[t["id"]]["text"]
        seq, errs = [], 0
        for k in range(args.repeat):
            r = harness.detect(text, mode=args.mode)
            total_cost += r.get("cost_usd") or 0.0
            if r.get("error"):
                errs += 1
                seq.append("E")
            else:
                seq.append("1" if r.get("is_violation") else "0")
            print(f"  {t['id']:12s} {k+1}/{args.repeat} -> {seq[-1]}  ${total_cost:.4f}")
        labels = [s for s in seq if s != "E"]
        n_v = labels.count("1")
        rows.append({
            "id": t["id"], "kind": t["kind"], "gold": t["gold"],
            "lang": by_id[t["id"]].get("lang"),
            "scenario": by_id[t["id"]].get("scenario_id"),
            "seq": "".join(seq), "n_violation": n_v, "n_ok": len(labels),
            "flapping": len(set(labels)) > 1, "errs": errs,
        })

    stable = [r for r in rows if not r["flapping"] and not r["errs"]]
    flappy = [r for r in rows if r["flapping"]]
    err = [r for r in rows if r["errs"]]

    lines = [
        "# 判定の揺れ（同一条件で繰り返し）", "",
        f"対象 {len(targets)}件 × {args.repeat}回 = {total_calls}回 / コスト ${total_cost:.4f} / {time.time()-t0:.0f}s", "",
        "## まとめ", "",
        "| 区分 | 件数 |", "|---|---|",
        f"| 全回一致（安定） | **{len(stable)}件** |",
        f"| 揺れた | **{len(flappy)}件** |",
        f"| エラーを含む | {len(err)}件 |",
        "",
        "## ケース別", "",
        "| kind | id | 言語 | シナリオ | 正解 | 判定の並び | 違反と判定した回数 | 揺れ |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['kind']} | {r['id']} | {r['lang']} | {r['scenario']} | {r['gold']} | "
            f"`{r['seq']}` | {r['n_violation']}/{r['n_ok']} | {'**あり**' if r['flapping'] else '—'} |"
        )
    lines += ["", "判定の並び: `1`=違反, `0`=違反でない, `E`=エラー。", ""]

    text = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"\n書き出し: {args.out}")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
