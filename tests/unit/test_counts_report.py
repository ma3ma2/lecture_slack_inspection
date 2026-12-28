"""evals/counts_report.py の集計を、合成データの期待値で固定するテスト。

データは tests/fixtures/eval/ の架空のもの（実データではない）。API は呼ばない。
期待値は手で数えたもの。集計の出力を貼り直して合わせないこと。
"""
import importlib.util
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EVAL_FIXTURES = ROOT / "tests" / "fixtures" / "eval"
GOLD = EVAL_FIXTURES / "gold_synthetic.jsonl"
PRED = EVAL_FIXTURES / "pred_synthetic.jsonl"

# evals/ はパッケージではないので、ファイルから直接読み込む
_spec = importlib.util.spec_from_file_location("counts_report", ROOT / "evals" / "counts_report.py")
counts_report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(counts_report)

EXPECTED_COUNTS = {
    "ar": {"tp": 0, "fn": 0, "fp": 1, "tn": 0},
    "en": {"tp": 2, "fn": 0, "fp": 0, "tn": 1},
    "fr": {"tp": 0, "fn": 1, "fp": 0, "tn": 0},
    "ja": {"tp": 1, "fn": 1, "fp": 1, "tn": 1},
    "mixed": {"tp": 1, "fn": 0, "fp": 0, "tn": 0},
    "zh": {"tp": 0, "fn": 1, "fp": 0, "tn": 0},
    "?": {"tp": 0, "fn": 0, "fp": 0, "tn": 1},
    "ja+en": {"tp": 1, "fn": 0, "fp": 0, "tn": 0},
    "sw+en": {"tp": 0, "fn": 0, "fp": 0, "tn": 1},
    "ALL": {"tp": 5, "fn": 3, "fp": 2, "tn": 4},
}

EXPECTED_REPORT = """\
# 件数つき集計 (synthetic)

対象 15件 / pred に無い id: 1件

| 言語 | 全体 | 違反 | 正常 | 検知(TP) | 見逃し(FN) | 誤検知(FP) | 正常判定(TN) | 再現率 | 誤検知率 | 適合率 | F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ar | 1 | 0 | 1 | 0 | 0 | 1 | 0 | — | 100.0% (1/1) | 0.0% (0/1) | 0.000 |
| en | 3 | 2 | 1 | 2 | 0 | 0 | 1 | 100.0% (2/2) | 0.0% (0/1) | 100.0% (2/2) | 1.000 |
| fr | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 0.0% (0/1) | — | — | 0.000 |
| ja | 4 | 2 | 2 | 1 | 1 | 1 | 1 | 50.0% (1/2) | 50.0% (1/2) | 50.0% (1/2) | 0.500 |
| mixed | 1 | 1 | 0 | 1 | 0 | 0 | 0 | 100.0% (1/1) | — | 100.0% (1/1) | 1.000 |
| zh | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 0.0% (0/1) | — | — | 0.000 |
| ? | 1 | 0 | 1 | 0 | 0 | 0 | 1 | — | 0.0% (0/1) | — | 0.000 |
| ja+en | 1 | 1 | 0 | 1 | 0 | 0 | 0 | 100.0% (1/1) | — | 100.0% (1/1) | 1.000 |
| sw+en | 1 | 0 | 1 | 0 | 0 | 0 | 1 | — | 0.0% (0/1) | — | 0.000 |
| **全体** | 14 | 8 | 6 | 5 | 3 | 2 | 4 | 62.5% (5/8) | 33.3% (2/6) | 71.4% (5/7) | 0.667 |
"""


@pytest.fixture
def gold():
    return counts_report.load_jsonl(GOLD)


@pytest.fixture
def pred():
    return counts_report.load_jsonl(PRED)


def test_fixtures_are_synthetic_and_have_no_text(gold, pred):
    """合成データの印があり、集計に使う欄以外（投稿の本文など）を持たない。"""
    assert all(r["synthetic"] is True for r in gold + pred)
    assert all(set(r) == {"id", "lang", "label", "synthetic"} for r in gold)
    assert all(set(r) == {"id", "label", "synthetic"} for r in pred)


@pytest.mark.parametrize(
    "label, pred_label, expected",
    [(1, 1, "tp"), (1, 0, "fn"), (0, 1, "fp"), (0, 0, "tn")],
)
def test_classify(label, pred_label, expected):
    assert counts_report.classify(label, pred_label) == expected


def test_aggregate_counts_by_language(gold, pred):
    agg, missing = counts_report.aggregate(gold, pred)
    assert agg == EXPECTED_COUNTS
    assert missing == 1


def test_missing_id_is_not_counted_as_miss():
    """pred に無い id は見逃し（FN）に混ぜず、別に数える。"""
    agg, missing = counts_report.aggregate([{"id": "a", "lang": "ja", "label": 1}], [])
    assert agg == {}
    assert missing == 1


def test_aggregate_does_not_depend_on_row_order(gold, pred):
    # 同じ id が重複する行は「後の行を使う」ので、並べ替える前に 1 行にまとめる
    unique_pred = list({str(r["id"]): r for r in pred}.values())
    rng = random.Random(0)
    rng.shuffle(gold)
    rng.shuffle(unique_pred)
    agg, missing = counts_report.aggregate(gold, unique_pred)
    assert agg == EXPECTED_COUNTS
    assert missing == 1


def test_sort_langs_puts_known_languages_first():
    agg = dict.fromkeys(["sw+en", "ALL", "zh", "?", "ja", "ar"])
    assert counts_report.sort_langs(agg) == ["ar", "ja", "zh", "?", "sw+en"]


def test_ratio_shows_counts_and_handles_zero_denominator():
    assert counts_report.ratio(1, 3) == "33.3% (1/3)"
    assert counts_report.ratio(0, 0) == "—"


def test_report_with_no_rows():
    report = counts_report.build_report([], [])
    assert report.startswith("# 件数つき集計\n")
    assert report.endswith("| **全体** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — | — | — | 0.000 |\n")


def test_cli_prints_and_writes_expected_report(monkeypatch, capsys, tmp_path):
    out = tmp_path / "sub" / "counts.md"
    argv = ["counts_report.py", "--gold", str(GOLD), "--pred", str(PRED), "--name", "synthetic"]
    monkeypatch.setattr(sys, "argv", argv + ["--out", str(out)])

    assert counts_report.main() == 0
    assert out.read_text(encoding="utf-8") == EXPECTED_REPORT
    assert capsys.readouterr().out == f"書き出し: {out}\n{EXPECTED_REPORT}\n"
