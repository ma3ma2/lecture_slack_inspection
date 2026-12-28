#!/usr/bin/env python3
"""2段目の検証（候補1位の条文に当てはまるかを yes/no で聞く）が効くかを試す。

**何を切り分けるか**
  1回目は正解の条文を候補1位に挙げながら decision=safe にしている（見逃し10件中9件）。
  つまり条文の検索は成功していて、失敗しているのは「当てはまると認めるか」の判断だけ。
  そこで候補1位の条文を渡し、**判定ではなく該当性だけ**を聞く。

**正常側も混ぜる**
  見逃しだけ試すと「何でも yes と言う」実装でも通ってしまう。正しく safe と判定できた
  正常投稿にも同じ質問をして、no を保てるか（＝誤検知が増えないか）を同時に見る。

**本番と同じ1回目を使う**
  候補は自作せず、パイプラインの1回目（judge_decision + article_guide + chat_output）を
  そのまま呼んで得る。2段目だけを差し替えて評価する。

**貼れる出力**
  出るのは条文ID・yes/no・件数だけ。投稿本文も判定理由も出さない。

使い方:
  # 見逃し10件 + 正常12件
  python evals/probe_verify.py --gold data/eval/dev.jsonl \
      --fn-from reports/pred_bedrock_all.jsonl --control 12 \
      --out reports/verify_probe.md

  # 対象の確認だけ
  python evals/probe_verify.py --gold data/eval/dev.jsonl \
      --fn-from reports/pred_bedrock_all.jsonl --control 12 --dry-run

前提: AWS_PROFILE を設定し、aws sso login 済みであること。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "evals" / "promptfoo"))

ARTICLES_PATH = REPO / "lambda" / "common" / "data" / "articles.json"
PROMPTS_DIR = REPO / "lambda" / "app_inspect" / "services" / "data" / "prompts"

TEXT_PLACEHOLDERS = ["(input の投稿)", "{{text}}", "{{ text }}", "{{input}}", "{{ input }}"]

# 1回目: 本番 violation_detector._judge_by_chat_pipeline と同じスキーマ
STAGE1_FORMAT = {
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

# 2段目: 該当性だけを聞く（判定はさせない）
STAGE2_PROMPT = """あなたはコミュニティのモデレーター補助です。
以下の投稿が、下の**1つの条文**が禁じている行為に該当するかだけを判定してください。
「警告すべきか」は聞いていません。該当するかどうかだけ答えてください。

## 条文
- {aid} {title}: {content}

## 判定のしかた
- 投稿が、この条文の対象となる**具体的な行為**を行っている・行おうとしているなら yes
- この条文の主題に**触れているだけ**、話題として言及しているだけ、質問しているだけなら no
- 条文に書かれていない行為を勝手に補って yes にしない
- 迷った場合は、行為が投稿の言葉として読み取れるかどうかで決める

## 投稿
{text}

## 出力
applies: "yes" または "no"
grounds: 判断の決め手を1文で（40文字以内）
"""

STAGE2_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "article_applies",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "applies": {"type": "string", "enum": ["yes", "no"]},
                "grounds": {"type": "string"},
            },
            "required": ["applies", "grounds"],
            "additionalProperties": False,
        },
    },
}


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_articles() -> tuple[list[dict], dict[str, dict]]:
    data = json.loads(ARTICLES_PATH.read_text(encoding="utf-8"))
    arts = data if isinstance(data, list) else data.get("articles", [])
    out, by_id = [], {}
    for a in arts:
        aid = str(a.get("id") or "").strip()
        if not aid:
            continue
        item = {
            "id": aid,
            "article": (a.get("article") or "").strip(),
            "content": (a.get("content") or "").strip(),
        }
        out.append(item)
        by_id[aid] = item
    return out, by_id


def articles_text(articles: list[dict]) -> str:
    return "\n".join(
        [f"- {a['id']} {a.get('article', '')}: {a.get('content', '')}" for a in articles]
    )


def build_stage1(text: str, articles: list[dict]) -> tuple[str, bool]:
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
    ap.add_argument("--pred", help="正常側の対照を選ぶための pred")
    ap.add_argument("--control", type=int, default=0, help="正常（正しく safe）の件数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="bedrock")
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    gold = load_jsonl(Path(args.gold))
    by_id_gold = {str(g["id"]): g for g in gold}
    articles, art_by_id = load_articles()
    if not articles:
        print("条文の読み込みに失敗しました")
        return 1

    targets: list[dict] = []
    pred = {}
    if args.fn_from or args.pred:
        src = args.pred or args.fn_from
        pred = {str(r["id"]): r for r in load_jsonl(Path(src))}

    if args.ids:
        for s in args.ids.split(","):
            gid = s.strip()
            if gid in by_id_gold:
                targets.append({"id": gid, "kind": "指定"})
    if args.fn_from:
        for g in gold:
            gid = str(g["id"])
            p = pred.get(gid)
            if p is not None and int(g["label"]) == 1 and not p.get("label"):
                targets.append({"id": gid, "kind": "見逃し"})

    if args.control:
        if not pred:
            print("--control を使うには --pred（または --fn-from）が必要です")
            return 2
        pool = []
        taken = {t["id"] for t in targets}
        for g in gold:
            gid = str(g["id"])
            p = pred.get(gid)
            if p is None or gid in taken:
                continue
            if int(g["label"]) == 0 and not p.get("label"):
                pool.append(gid)
        rng = random.Random(args.seed)
        rng.shuffle(pool)
        for gid in pool[: args.control]:
            targets.append({"id": gid, "kind": "正常"})

    if not targets:
        print("対象がありません")
        return 2

    print(f"対象 {len(targets)}件  mode={args.mode}  dry_run={args.dry_run}")
    _, injected = build_stage1(by_id_gold[targets[0]["id"]]["text"], articles)
    print(f"1回目プロンプトの本文差し込み: {'OK' if injected else 'NG'}")
    if not injected:
        print("ERR: 本文プレースホルダが見つかりません（TEXT_PLACEHOLDERS を確認）")
        return 3
    for t in targets:
        g = by_id_gold[t["id"]]
        print(f"  {t['kind']:4s} {t['id']:12s} lang={g.get('lang', '?'):8s} "
              f"scenario={g.get('scenario_id', '?'):6s} gold={g.get('article') or '-'}")
    if args.dry_run:
        print("\n--dry-run のため API は呼んでいません。")
        return 0

    import harness  # noqa: E402

    client = harness._bedrock_client() if args.mode == "bedrock" else harness.get_client()
    model = harness.MODELS[args.mode]

    rows, tin, tout, t0 = [], 0, 0, time.time()
    for i, t in enumerate(targets, 1):
        g = by_id_gold[t["id"]]
        gold_art = (g.get("article") or "").strip()

        # 1回目（本番と同じ）
        decision, top1, err1 = "", "", None
        try:
            p1, _ = build_stage1(g["text"], articles)
            r1 = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": p1}],
                response_format=STAGE1_FORMAT,
            )
            d1 = json.loads((r1.choices[0].message.content or "").strip() or "{}")
            decision = str(d1.get("decision") or "")
            cands = [str(c).strip() for c in (d1.get("candidates") or [])]
            top1 = cands[0] if cands else ""
            u = getattr(r1, "usage", None)
            if u:
                tin += getattr(u, "prompt_tokens", 0) or 0
                tout += getattr(u, "completion_tokens", 0) or 0
        except Exception as e:
            err1 = str(e)[:160]

        # 2段目（候補1位の条文で該当性を確認）
        applies, err2 = "", None
        if top1 and top1 in art_by_id:
            a = art_by_id[top1]
            try:
                p2 = STAGE2_PROMPT.format(
                    aid=a["id"], title=a["article"], content=a["content"], text=g["text"]
                )
                r2 = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": p2}],
                    response_format=STAGE2_FORMAT,
                )
                d2 = json.loads((r2.choices[0].message.content or "").strip() or "{}")
                applies = str(d2.get("applies") or "")
                u = getattr(r2, "usage", None)
                if u:
                    tin += getattr(u, "prompt_tokens", 0) or 0
                    tout += getattr(u, "completion_tokens", 0) or 0
            except Exception as e:
                err2 = str(e)[:160]

        # 2段構えを適用した場合の最終判定: 2段目が yes なら warn
        final = "warn" if applies == "yes" else ("safe" if applies == "no" else decision)
        rows.append({
            "kind": t["kind"], "id": t["id"], "lang": g.get("lang"),
            "scenario": g.get("scenario_id"), "gold": gold_art or "-",
            "decision": decision or "-", "top1": top1 or "-",
            "top1_ok": bool(gold_art) and top1 == gold_art,
            "applies": applies or "-", "final": final,
            "err": err1 or err2,
        })
        print(f"  {i}/{len(targets)} {t['id']:12s} 1回目={decision:5s} top1={top1:12s} "
              f"2段目={applies:4s} → 最終={final:5s}"
              f"{('  ERR: ' + rows[-1]['err']) if rows[-1]['err'] else ''}")

    fn = [r for r in rows if r["kind"] == "見逃し" and not r["err"]]
    ctrl = [r for r in rows if r["kind"] == "正常" and not r["err"]]
    fn_saved = [r for r in fn if r["applies"] == "yes"]
    ctrl_broken = [r for r in ctrl if r["applies"] == "yes"]
    top1_ok = [r for r in rows if r["top1_ok"]]

    lines = [
        "# 2段目の検証（候補1位の条文に当てはまるか）を試す", "",
        f"対象 {len(rows)}件 / 所要 {time.time()-t0:.0f}s / 入力 {tin:,} tok / 出力 {tout:,} tok", "",
        "## まとめ", "",
        "| 区分 | 件数 | 結果 |", "|---|---|---|",
        f"| 1回目の候補1位が正解 | {len(top1_ok)}/{len(rows)} | 条文の検索は機能 |",
        f"| 見逃し → 2段目で warn に転じた | **{len(fn_saved)}/{len(fn)}** | 拾えた見逃し |",
        f"| 正常 → 2段目で warn に転じた | **{len(ctrl_broken)}/{len(ctrl)}** | 新たに増える誤検知 |",
        "",
        "2段構えを全体に適用した場合の見込み（このサンプルの範囲）:",
        f"- 見逃し: 10 → 約 {10 - len(fn_saved)}",
        f"- 誤検知: 8 → 約 {8 + len(ctrl_broken)}",
        "",
        "## ケース別", "",
        "| 群 | id | 言語 | 正解の条文 | 1回目 | 候補1位 | 1位=正解 | 2段目 | 最終 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['kind']} | {r['id']} | {r['lang']} | {r['gold']} | {r['decision']} | "
            f"{r['top1']} | {'★' if r['top1_ok'] else '—'} | {r['applies']} | {r['final']}"
            f"{' ERR' if r['err'] else ''} |"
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
