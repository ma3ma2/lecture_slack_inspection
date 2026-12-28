# 評価集計のテスト用データ（合成）

`tests/unit/test_counts_report.py` が使う、**手で作った架空のデータ**です。実際の評価データ・投稿・判定結果は含みません。

- 投稿の本文の欄は、作りものも含めて置いていません（集計は `id`・`lang`・`label` しか使わないため）
- id・言語・ラベルの組み合わせは、集計の分岐を通すために決めたものです。率に意味はありません
- 実データ（`data/eval/`、`reports/pred_*.jsonl`）から行を写さないでください

| ファイル | 内容 |
|---|---|
| `gold_synthetic.jsonl` | 正解 15 件 |
| `pred_synthetic.jsonl` | 判定結果。並び順は gold と違う |

入れてある境界: pred に無い id（`syn-08`）、gold に無い id（`syn-99`）、同じ id の重複（`syn-02`、後の行を使う）、数値と文字列の id（`13`）、`label` が null（`syn-14`・`syn-15`）、`lang` が null（`syn-14`）、言語混在（`mixed`・`ja+en`・`sw+en`）、違反だけ・正常だけの言語、空行。
