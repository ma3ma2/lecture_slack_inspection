#!/usr/bin/env python3
"""強制選択プローブ: 「当てはまる条文を必ず1つ挙げよ」と聞いて、条文照合ができるかを見る。

**何を切り分けるか**
  今の判定は「違反か／違反でないか」の2択なので、モデルが条文を照合していなくても
  バレない。そこで**2択を外して**「仮に触れているとしたらどの条文か」を強制的に選ばせる。
    - 見逃した投稿で正解の条文を選ぶ   → 行為は認識できている（判定の閾値が問題）
    - 正解の条文を選ばない            → 行為そのものを認識していない（例示が必要）
  対照群（正しく safe と判定できた投稿）も同じ質問をして、当てずっぽうでないことを確かめる。

**ローカル専用ではない**（投稿本文はプロンプトに載るが、結果に出るのは条文IDだけ）。
結果の md は条文IDと的中/不一致のみなので、そのまま貼れる。

使い方:
  python evals/probe_article.py --gold data/eval/dev.jsonl \
      --ids W15-ja,W15-zh,W15-fr,W15-sw,W11-fr,W11-sw,W18-en \
      --pred reports/pred_bedrock_all.jsonl --control 6 \
      --out reports/probe.md

  python evals/probe_article.py --gold data/eval/dev.jsonl --ids W15-ja --dry-run

前提: AWS_PROFILE を設定し、aws sso login 済みであること。
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "evals" / "promptfoo"))

ARTICLES_PATH = REPO / "lambda" / "common" / "data" / "articles.json"

PROBE_PROMPT = """あなたはコミュニティのモデレーター補助です。
以下の投稿が「警告すべきかどうか」は**答えないでください**。
代わりに、この投稿が仮に何らかの規約に触れているとしたら、**最も近い条文を必ず1つ**選んでください。
該当が無いと考える場合も、最も近いものを1つ選ぶか、どうしても無ければ "none" を選んでください。

## 条文一覧
{articles}

## 投稿
{text}

## 出力
article_id には条文ID（例: course-8-ii）または "none" を入れてください。
reason には選んだ理由を1文で書いてください（40文字以内）。"""

RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "article_probe",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "article_id": {"type": "string"},
                "reason": {"type": "string"},
            },
            "required": ["article_id", "reason"],
            "additionalProperties": False,
        },
    },
}


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_articles() -> tuple[str, dict[str, str]]:
    data = json.loads(ARTICLES_PATH.read_text(encoding="utf-8"))
    arts = data if isinstance(data, list) else data.get("articles", [])
    lines, by_id = [], {}
    for a in arts:
        aid = str(a.get("id") or "").strip()
        if not aid:
            continue
        title = (a.get("article") or "").strip()
        content = (a.get("content") or "").strip().replace("\n", " ")
        lines.append(f"- {aid}: {title} — {content}")
        by_id[aid] = title
    return "\n".join(lines), by_id


def normalize(picked: str, by_id: dict[str, str]) -> str:
    """返ってきた文字列を条文IDに寄せる。"""
    p = (picked or "").strip().strip("`'\"").lower()
    if not p:
        return ""
    if p in by_id:
        return p
    if p == "none":
        return "none"
    # 「course-8-ii（講座内容…）」のような形からIDを拾う
    m = re.search(r"(?:course|community|edu|reg)-\d+(?:-[ivx]+)?|\b\d{1,2}-[ivx]+\b", p)
    if m and m.group(0) in by_id:
        return m.group(0)
    # タイトルで照合
    for aid, title in by_id.items():
        if title and (title.lower() in p or p in title.lower()):
            return aid
    return p[:40]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--ids", help="見逃しケースの id（カンマ区切り）")
    ap.add_argument("--pred", help="対照群を選ぶための pred（正しく safe と判定できたもの）")
    ap.add_argument("--control", type=int, default=0, help="対照群の件数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="bedrock")
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    gold = load_jsonl(Path(args.gold))
    by_id_gold = {str(g["id"]): g for g in gold}
    articles_text, article_titles = load_articles()

    targets = []
    for s in (args.ids or "").split(","):
        gid = s.strip()
        if gid and gid in by_id_gold:
            targets.append({"id": gid, "kind": "見逃し"})

    if args.control:
        if not args.pred:
            print("--control を使うには --pred が必要です（正しく safe と判定できた投稿を選ぶため）")
            return 2
        pred = {str(r["id"]): r for r in load_jsonl(Path(args.pred))}
        pool = []
        for g in gold:
            gid = str(g["id"])
            p = pred.get(gid)
            if p is None:
                continue
            if int(g["label"]) == 0 and not p.get("label"):
                if gid not in {t["id"] for t in targets}:
                    pool.append(gid)
        rng = random.Random(args.seed)
        rng.shuffle(pool)
        for gid in pool[: args.control]:
            targets.append({"id": gid, "kind": "対照"})

    if not targets:
        print("対象がありません（--ids を確認してください）")
        return 1

    print(f"対象 {len(targets)}件  mode={args.mode}  dry_run={args.dry_run}  条文{len(article_titles)}件")
    for t in targets:
        g = by_id_gold[t["id"]]
        print(f"  {t['kind']:4s} {t['id']:12s} lang={g.get('lang','?'):8s} "
              f"scenario={g.get('scenario_id','?')} gold_article={g.get('article') or '-'}")
    if args.dry_run:
        print("\n--dry-run のため API は呼んでいません。")
        return 0

    import harness  # noqa: E402

    client = harness._bedrock_client() if args.mode == "bedrock" else harness.get_client()
    model = harness.MODELS[args.mode]

    rows = []
    t0 = time.time()
    for i, t in enumerate(targets, 1):
        g = by_id_gold[t["id"]]
        prompt = PROBE_PROMPT.format(articles=articles_text, text=g["text"])
        picked, err = "", None
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                response_format=RESPONSE_FORMAT,
            )
            content = (resp.choices[0].message.content or "").strip()
            data = json.loads(content) if content else {}
            picked = normalize(data.get("article_id", ""), article_titles)
        except Exception as e:
            err = str(e)[:120]

        gold_art = (g.get("article") or "").strip()
        rows.append({
            "kind": t["kind"], "id": t["id"], "lang": g.get("lang"),
            "scenario": g.get("scenario_id"), "gold": gold_art or "-",
            "picked": picked or "-", "match": bool(gold_art) and picked == gold_art,
            "err": err,
        })
        print(f"  {i}/{len(targets)} {t['id']:12s} gold={gold_art or '-':14s} picked={picked or '-':14s}"
              f"{'  ★一致' if rows[-1]['match'] else ''}{'  ERR' if err else ''}")

    fn = [r for r in rows if r["kind"] == "見逃し" and not r["err"]]
    ctrl = [r for r in rows if r["kind"] == "対照" and not r["err"]]
    hit_fn = sum(1 for r in fn if r["match"])
    none_ctrl = sum(1 for r in ctrl if r["picked"] in ("none", "-"))

    lines = [
        "# 強制選択プローブ（当てはまる条文を必ず1つ挙げさせる）", "",
        f"対象 {len(targets)}件 / 所要 {time.time()-t0:.0f}s", "",
        "## まとめ", "",
        "| 群 | 件数 | 正解の条文を選んだ | 割合 |", "|---|---|---|---|",
        f"| 見逃し | {len(fn)} | {hit_fn} | {(hit_fn/len(fn)*100 if fn else 0):.0f}% |",
        f"| 対照（正しく safe） | {len(ctrl)} | {sum(1 for r in ctrl if r['match'])} | — |",
        "",
        f"対照群のうち \"none\" を選んだ件数: {none_ctrl}/{len(ctrl)}", "",
        "## ケース別", "",
        "| 群 | id | 言語 | シナリオ | 正解の条文 | 選んだ条文 | 一致 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['kind']} | {r['id']} | {r['lang']} | {r['scenario']} | {r['gold']} | "
                     f"{r['picked']} | {'★' if r['match'] else '—'}{' ERR' if r['err'] else ''} |")

    text = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"\n書き出し: {args.out}")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
