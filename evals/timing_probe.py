#!/usr/bin/env python3
"""判定時間を測る（1投稿あたりの中央値・95パーセンタイル）。

発注書の「４．性能・品質の目標」は、判定時間の中央値と95パーセンタイルを示すことを求めている。
run_baseline.py は時間を記録しないので、ここで測る。

**測り方**
  指定件数をランダムに抜き、1件ずつ harness.detect() を呼んで経過時間を記録する。
  1件目の内訳にはクライアント初期化が含まれるため、結果には含めるが 60秒を超えるものは
  外れ値として別記する（接続の初回コスト）。

使い方:
  python evals/timing_probe.py --gold data/eval/dev.jsonl --n 40 --seed 0 \
      --mode bedrock_verify --out reports/timing.md
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "evals" / "promptfoo"))


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pctl(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    k = int(round((len(s) - 1) * q))
    return s[k]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="bedrock_verify")
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    gold = load_jsonl(Path(args.gold))
    rng = random.Random(args.seed)
    picked = gold if args.n >= len(gold) else rng.sample(gold, args.n)

    print(f"対象 {len(picked)}件  mode={args.mode}  seed={args.seed}")
    if args.dry_run:
        print("--dry-run のため API は呼んでいません。")
        return 0

    import harness  # noqa: E402

    times: list[float] = []
    t0 = time.time()
    for i, g in enumerate(picked, 1):
        s = time.perf_counter()
        try:
            harness.detect(g["text"], mode=args.mode)
            err = ""
        except Exception as e:  # 時間は失敗も含めて記録する
            err = str(e)[:80]
        el = time.perf_counter() - s
        times.append(el)
        if i % 10 == 0 or i == len(picked):
            print(f"  {i}/{len(picked)} 直近 {el:.2f}s")
    wall = time.time() - t0

    normal = [t for t in times if t < 60]
    med = statistics.median(times)
    lines = [
        "# 判定時間", "",
        f"対象 {len(times)}件 / mode={args.mode} / 合計 {wall:.0f}s", "",
        "| 指標 | 値 |", "|---|---|",
        f"| 中央値 | {med:.2f}s |",
        f"| 平均 | {statistics.mean(times):.2f}s |",
        f"| 95パーセンタイル | {pctl(times, 0.95):.2f}s |",
        f"| 最大 | {max(times):.2f}s |",
        f"| 最小 | {min(times):.2f}s |",
        f"| 60秒超の外れ値 | {len(times) - len(normal)}件 |",
        "", "1投稿あたりの費用は、この計測とは別に料金表から算出する。", "",
    ]
    text = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"書き出し: {args.out}")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
