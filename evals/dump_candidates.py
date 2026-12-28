#!/usr/bin/env python3
"""1回目の判定が実際に出している「候補条文3件」を取り出す。

**なぜ必要か**
  今のパイプラインは1回目で decision と candidates(3件) を同時に出しているが、
  candidates はどこにも記録されず捨てられている。見逃しが起きたとき
  「正解の条文が候補にすら入っていないのか」「候補には入っているのに safe と
  判定したのか」で、次の打ち手がまったく変わる。
    - 候補に入っている → 候補を yes/no で確認する2段構えが効く見込み
    - 候補に入っていない → 2段構えでも届かない。候補の作り方から変える必要がある

**本番と同じ形で聞く**
  judge_decision.txt(投稿本文を差し込み) + article_guide.txt + judge_decision_chat_output.txt
  を連結し、本番と同じ response_format で呼ぶ。プロンプトを書き換えたり要約したりしない。

**貼れる出力**
  出るのは条文ID・decision・件数だけ。reason は文字数だけ出す（本文は出さない）。

使い方:
  # 見逃し全件の候補を見る
  python evals/dump_candidates.py --gold data/eval/dev.jsonl \
      --fn-from reports/pred_bedrock_all.jsonl --out reports/cands_fn.md

  # id を直接指定
  python evals/dump_candidates.py --gold data/eval/dev.jsonl --ids W15-ja,W15-fr --out reports/cands.md

  # API を叩かず対象だけ確認
  python evals/dump_candidates.py --gold data/eval/dev.jsonl --fn-from reports/pred_bedrock_all.jsonl --dry-run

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

ARTICLES_PATH = REPO / "lambda" / "common" / "data" / "articles.json"
PROMPTS_DIR = REPO / "lambda" / "app_inspect" / "services" / "data" / "prompts"

# 本番 judge_decision.txt の中で投稿本文に差し替えられる目印。
# 実物が違っていた場合に黙って壊れないよう、候補を順に試して見つからなければ止める。
TEXT_PLACEHOLDERS = ["(input の投稿)", "{{text}}", "{{ text }}", "{{input}}", "{{ input }}"]

# 本番 violation_detector._judge_by_chat_pipeline と同じ response_format
RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "warn_decision_cands",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "decision": {"type": "string", "enum": ["warn", "safe"]},
                "candidates": {"type": "array", "items": {"type": "string"}},
                "reason": {"type": "string"},
            },
            "required": ["decision", "candidates", "reason"],
            "additionalProperties": False,
        },
    },
}


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_articles() -> tuple[list[dict], dict[str, str]]:
    data = json.loads(ARTICLES_PATH.read_text(encoding="utf-8"))
    arts = data if isinstance(data, list) else data.get("articles", [])
    out, titles = [], {}
    for a in arts:
        aid = str(a.get("id") or "").strip()
        if not aid:
            continue
        out.append(
            {
                "id": aid,
                "article": (a.get("article") or "").strip(),
                "content": (a.get("content") or "").strip(),
            }
        )
        titles[aid] = (a.get("article") or "").strip()
    return out, titles


def articles_text(articles: list[dict]) -> str:
    return "\n".join(
        [f"- {a['id']} {a.get('article', '')}: {a.get('content', '')}" for a in articles]
    )


def build_prompt(text: str, articles: list[dict]) -> tuple[str, bool]:
    """本番と同じ3ファイル連結。戻り値は (プロンプト, 本文を差し込めたか)。"""
    part1 = (PROMPTS_DIR / "judge_decision.txt").read_text(encoding="utf-8")
    part1 = part1.replace("{{articles_text}}", articles_text(articles))
    part1 = part1.replace("{{ articles_text }}", articles_text(articles))
    injected = False
    for ph in TEXT_PLACEHOLDERS:
        if ph in part1:
            part1 = part1.replace(ph, text)
            injected = True
            break
    part2 = (PROMPTS_DIR / "article_guide.txt").read_text(encoding="utf-8")
    part3 = (PROMPTS_DIR / "judge_decision_chat_output.txt").read_text(encoding="utf-8")
    return part1 + part2 + part3, injected


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--ids", help="対象 id（カンマ区切り）")
    ap.add_argument("--fn-from", help="この pred で見逃しになっている id を対象にする")
    ap.add_argument("--mode", default="bedrock")
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    gold = load_jsonl(Path(args.gold))
    by_id = {str(g["id"]): g for g in gold}
    articles, titles = load_articles()
    if not articles:
        print("条文の読み込みに失敗しました")
        return 1

    targets: list[str] = []
    if args.ids:
        targets = [s.strip() for s in args.ids.split(",") if s.strip() in by_id]
    if args.fn_from:
        pred = {str(r["id"]): r for r in load_jsonl(Path(args.fn_from))}
        for g in gold:
            gid = str(g["id"])
            p = pred.get(gid)
            if p is None:
                continue
            if int(g["label"]) == 1 and not p.get("label"):
                targets.append(gid)
    if not targets:
        print("対象がありません（--ids か --fn-from を指定してください）")
        return 2

    print(f"対象 {len(targets)}件  mode={args.mode}  条文{len(articles)}件  dry_run={args.dry_run}")

    # 1件目でプロンプトの組み立てを検証する（本文が差し込めていないと無意味な結果になる）
    probe_prompt, injected = build_prompt(by_id[targets[0]]["text"], articles)
    print(f"プロンプト長 {len(probe_prompt):,} 文字 / 投稿本文の差し込み: {'OK' if injected else 'NG'}")
    if not injected:
        print("ERR: judge_decision.txt に既知の本文プレースホルダが見つかりません。")
        print("     本番の差し込み位置を確認してください（TEXT_PLACEHOLDERS を更新）。")
        return 3

    for gid in targets:
        g = by_id[gid]
        print(f"  {gid:12s} lang={g.get('lang', '?'):8s} scenario={g.get('scenario_id', '?'):6s} "
              f"gold={g.get('article') or '-'}")
    if args.dry_run:
        print("\n--dry-run のため API は呼んでいません。")
        return 0

    import harness  # noqa: E402

    client = harness._bedrock_client() if args.mode == "bedrock" else harness.get_client()
    model = harness.MODELS[args.mode]

    rows, tin, tout, t0 = [], 0, 0, time.time()
    for i, gid in enumerate(targets, 1):
        g = by_id[gid]
        prompt, _ = build_prompt(g["text"], articles)
        cands, decision, rlen, err = [], "", 0, None
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                response_format=RESPONSE_FORMAT,
            )
            raw = (resp.choices[0].message.content or "").strip()
            data = json.loads(raw) if raw else {}
            decision = str(data.get("decision") or "")
            cands = [str(c).strip() for c in (data.get("candidates") or [])][:3]
            rlen = len(str(data.get("reason") or ""))
            u = getattr(resp, "usage", None)
            if u:
                tin += getattr(u, "prompt_tokens", 0) or 0
                tout += getattr(u, "completion_tokens", 0) or 0
        except Exception as e:
            err = str(e)[:160]

        gold_art = (g.get("article") or "").strip()
        rows.append({
            "id": gid, "lang": g.get("lang"), "scenario": g.get("scenario_id"),
            "gold": gold_art or "-", "decision": decision or "-",
            "cands": cands, "in_cands": bool(gold_art) and gold_art in cands,
            "rank": (cands.index(gold_art) + 1) if (gold_art and gold_art in cands) else 0,
            "rlen": rlen, "err": err,
        })
        c = ",".join(cands) if cands else "-"
        print(f"  {i}/{len(targets)} {gid:12s} {decision:5s} gold={gold_art or '-':14s} "
              f"cands=[{c}]{'  ★' + str(rows[-1]['rank']) if rows[-1]['in_cands'] else ''}"
              f"{('  ERR: ' + err) if err else ''}")

    ok = [r for r in rows if not r["err"]]
    inc = [r for r in ok if r["in_cands"]]
    stuck = [r for r in ok if not r["in_cands"]]
    top1 = [r for r in ok if r["rank"] == 1]

    lines = [
        "# 1回目が出した候補条文（見逃し対象）", "",
        f"対象 {len(ok)}件 / 所要 {time.time()-t0:.0f}s / 入力 {tin:,} tok / 出力 {tout:,} tok", "",
        "## まとめ", "",
        "| 区分 | 件数 |", "|---|---|",
        f"| 正解の条文が候補3件に入っている | **{len(inc)}** |",
        f"| 候補に入っていない | {len(stuck)} |",
        f"| 候補の1位に正解がある | {len(top1)} |",
        "",
        "候補に入っているのに見逃しているなら、判定の閾値（safe への倒し方）が原因。",
        "候補に入っていないなら、条文の選び方そのものを変える必要がある。", "",
        "## ケース別", "",
        "| id | 言語 | シナリオ | 正解の条文 | decision | 候補1 | 候補2 | 候補3 | 順位 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        c = (r["cands"] + ["-", "-", "-"])[:3]
        lines.append(
            f"| {r['id']} | {r['lang']} | {r['scenario']} | {r['gold']} | {r['decision']} | "
            f"{c[0]} | {c[1]} | {c[2]} | {r['rank'] or '—'}{' ERR' if r['err'] else ''} |"
        )

    text = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"\n書き出し: {args.out}")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
