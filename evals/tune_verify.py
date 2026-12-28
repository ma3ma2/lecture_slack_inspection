#!/usr/bin/env python3
"""2段目の質問文を3案で比べる（全体を回さず、争点の18件だけで）。

**なぜ必要か**
  2段構えを全体（dev 250件）に適用したところ、見逃しは 10→3 と有意に改善したが、
  誤検知が 8→19 と有意に悪化した。悪化した11件はすべて「紛らわしい（安全）」の
  JH 系で、JH277(4) / JH276(3) / JH274(2) / JH132(2) の4系統に集中している。
  全体計測は1回20分かかるので、まず**この18件（改善7＋悪化11）だけ**で
  2段目の聞き方を比べ、全体を回す価値がある案に絞る。

**比べる案**
  cur    現行（条文を1つ渡して該当性だけを yes/no）
  act    先に「投稿が行っている行為」を1文で書かせ、その後に yes/no
  pick3  候補3件をまとめて渡し、当てはまるものを1つ選ばせる（無ければ none）
  q      現行＋「確認・相談・依頼の形は no」

**貼れる出力**
  出るのは条文IDと yes/no と件数だけ。投稿本文も判定理由も出さない。

使い方:
  python evals/tune_verify.py --gold data/eval/dev.jsonl \
      --ids W15-ar,W15-fr,W15-ja,W15-zh,W17-ar,W17-sw,W18-en,JH132-ar,JH277-ar,JH274-en,JH276-en,JH274-fr,JH277-fr,JH276-ja,JH277-ja,JH132-zh,JH276-zh,JH277-zh \
      --out reports/tune_verify.md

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

TEXT_PLACEHOLDERS = ["(input の投稿)", "{{text}}", "{{ text }}", "{{input}}", "{{ input }}"]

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

CUR = """あなたはコミュニティのモデレーター補助です。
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

ACT = """あなたはコミュニティのモデレーター補助です。
以下の投稿を読み、**まず投稿が実際に行っている行為を1文で書いてから**、
その行為が下の条文の禁じていることに当たるかを答えてください。

## 条文
- {aid} {title}: {content}

## 手順
1. 投稿の書き手が「している・しようとしている」行為を、投稿の言葉から読み取って1文にする
   （挨拶・感想・質問・相づちしか無い場合は "なし" とする）
2. その行為が、この条文の禁じている行為に当たるかを yes/no で答える
3. 条文の主題に触れているだけ、話題にしているだけの場合は no

## 投稿
{text}

## 出力
act: 投稿の書き手がしている・しようとしている行為（40文字以内、"なし" も可）
applies: "yes" または "no"
"""

Q = CUR.replace(
    "- 迷った場合は、行為が投稿の言葉として読み取れるかどうかで決める",
    "- 「〜してもいいですか」「〜は可能ですか」のような確認・相談・依頼の形になっている投稿は no\n"
    "- 迷った場合は、行為が投稿の言葉として読み取れるかどうかで決める",
)

PICK3 = """あなたはコミュニティのモデレーター補助です。
以下の投稿が、下の**3つの条文のうちどれか**が禁じている行為を行っているかを判定してください。

## 条文（候補3件）
{articles}

## 判定のしかた
- 投稿が、いずれかの条文の対象となる**具体的な行為**を行っている・行おうとしているなら、その条文IDを1つ選ぶ
- いずれの条文の主題に**触れているだけ**、話題にしているだけ、質問しているだけなら "none"
- 条文に書かれていない行為を勝手に補わない

## 投稿
{text}

## 出力
article_id: 当てはまる条文ID または "none"
grounds: 判断の決め手を1文で（40文字以内）
"""

FMT_APPLIES = {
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

# act は「行為 → 判定」の順に書かせる（プロパティ順が生成順になる）
FMT_ACT = {
    "type": "json_schema",
    "json_schema": {
        "name": "article_applies",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "act": {"type": "string"},
                "applies": {"type": "string", "enum": ["yes", "no"]},
            },
            "required": ["act", "applies"],
            "additionalProperties": False,
        },
    },
}

FMT_PICK = {
    "type": "json_schema",
    "json_schema": {
        "name": "article_pick",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "article_id": {"type": "string"},
                "grounds": {"type": "string"},
            },
            "required": ["article_id", "grounds"],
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


def line_of(a: dict) -> str:
    return f"- {a['id']} {a.get('article', '')}: {a.get('content', '')}"


def build_stage1(text: str, articles: list[dict]) -> tuple[str, bool]:
    part1 = (PROMPTS_DIR / "judge_decision.txt").read_text(encoding="utf-8")
    part1 = part1.replace("{{articles_text}}", "\n".join(line_of(a) for a in articles))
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
    ap.add_argument("--ids", required=True)
    ap.add_argument("--variants", default="cur,act,pick3,q")
    ap.add_argument("--mode", default="bedrock")
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    gold = load_jsonl(Path(args.gold))
    by_id_gold = {str(g["id"]): g for g in gold}
    articles, art_by_id = load_articles()

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    targets = [s.strip() for s in args.ids.split(",") if s.strip() in by_id_gold]
    if not targets:
        print("対象がありません（--ids を確認してください）")
        return 2

    print(f"対象 {len(targets)}件  案={','.join(variants)}  dry_run={args.dry_run}")
    _, injected = build_stage1(by_id_gold[targets[0]]["text"], articles)
    print(f"1回目プロンプトの本文差し込み: {'OK' if injected else 'NG'}")
    if not injected:
        return 3
    n_viol = sum(1 for gid in targets if int(by_id_gold[gid]["label"]) == 1)
    print(f"  内訳: 違反 {n_viol}件（維持したい） / 正常 {len(targets)-n_viol}件（落としたい）")
    for gid in targets:
        g = by_id_gold[gid]
        print(f"    {gid:12s} lang={g.get('lang', '?'):8s} gold={g.get('article') or '-'}")
    if args.dry_run:
        print("\n--dry-run のため API は呼んでいません。")
        return 0

    import harness  # noqa: E402

    client = harness._bedrock_client() if args.mode == "bedrock" else harness.get_client()
    model = harness.MODELS[args.mode]

    rows, tin, tout, t0 = [], 0, 0, time.time()

    def call(prompt: str, fmt: dict) -> dict:
        nonlocal tin, tout
        r = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            response_format=fmt,
        )
        u = getattr(r, "usage", None)
        if u:
            tin += getattr(u, "prompt_tokens", 0) or 0
            tout += getattr(u, "completion_tokens", 0) or 0
        raw = (r.choices[0].message.content or "").strip()
        return json.loads(raw) if raw else {}

    for i, gid in enumerate(targets, 1):
        g = by_id_gold[gid]
        gold_art = (g.get("article") or "").strip()
        rec = {"id": gid, "lang": g.get("lang"), "label": int(g["label"]), "gold": gold_art or "-"}
        try:
            p1, _ = build_stage1(g["text"], articles)
            d1 = call(p1, STAGE1_FORMAT)
            cands = [str(c).strip() for c in (d1.get("candidates") or [])]
            top = [c for c in cands if c in art_by_id][:3]
        except Exception as e:
            rec["err"] = str(e)[:120]
            rows.append(rec)
            print(f"  {i}/{len(targets)} {gid:12s} ERR: {rec['err']}")
            continue

        rec["top"] = top
        for v in variants:
            rec[v] = "-"
            if not top:
                continue
            try:
                if v == "act":
                    a = art_by_id[top[0]]
                    d = call(ACT.format(aid=a["id"], title=a["article"], content=a["content"], text=g["text"]), FMT_ACT)
                    rec[v] = d.get("applies") or "-"
                elif v == "pick3":
                    d = call(
                        PICK3.format(articles="\n".join(line_of(art_by_id[c]) for c in top), text=g["text"]),
                        FMT_PICK,
                    )
                    picked = str(d.get("article_id") or "").strip()
                    rec[v] = "yes" if picked in top else "no"
                    rec[v + "_pick"] = picked or "-"
                elif v == "q":
                    a = art_by_id[top[0]]
                    d = call(Q.format(aid=a["id"], title=a["article"], content=a["content"], text=g["text"]), FMT_APPLIES)
                    rec[v] = d.get("applies") or "-"
                else:  # cur
                    a = art_by_id[top[0]]
                    d = call(CUR.format(aid=a["id"], title=a["article"], content=a["content"], text=g["text"]), FMT_APPLIES)
                    rec[v] = d.get("applies") or "-"
            except Exception as e:
                rec[v] = "ERR"
                rec["err"] = str(e)[:120]
        rows.append(rec)
        print(f"  {i}/{len(targets)} {gid:12s} top1={top[0] if top else '-':12s} "
              + "  ".join(f"{v}={rec.get(v, '-')}" for v in variants))

    viol = [r for r in rows if r["label"] == 1 and "err" not in r]
    norm = [r for r in rows if r["label"] == 0 and "err" not in r]

    lines = [
        "# 2段目の質問文の比較（争点18件）", "",
        f"対象 {len(rows)}件 / 所要 {time.time()-t0:.0f}s / 入力 {tin:,} tok / 出力 {tout:,} tok", "",
        "違反 = 2段目が yes なら拾える（維持したい）。正常 = 2段目が yes だと誤検知（落としたい）。", "",
        "## まとめ", "",
        "| 案 | 違反で yes（多いほど良い） | 正常で yes（少ないほど良い） |",
        "|---|---|---|",
    ]
    for v in variants:
        yv = sum(1 for r in viol if r.get(v) == "yes")
        yn = sum(1 for r in norm if r.get(v) == "yes")
        lines.append(f"| {v} | {yv}/{len(viol)} | {yn}/{len(norm)} |")

    lines += ["", "## ケース別", "",
              "| id | 群 | 言語 | 正解の条文 | 候補1位 | " + " | ".join(variants) + " |",
              "|---|---|---|---|---|" + "---|" * len(variants)]
    for r in rows:
        grp = "違反" if r["label"] == 1 else "正常"
        cells = " | ".join(str(r.get(v, "-")) for v in variants)
        lines.append(
            f"| {r['id']} | {grp} | {r['lang']} | {r['gold']} | "
            f"{(r.get('top') or ['-'])[0]} | {cells}{' ERR' if 'err' in r else ''} |"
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
