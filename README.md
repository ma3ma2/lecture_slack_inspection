# 最終課題での取り組み

本リポジトリは講座が配布した Slack 監視アプリのフォークです。以下は最終課題（PJT04: 違反検知の精度向上と多言語対応）における個人の取り組みです。

## ① 取り組んだ課題と結論

判定モデルを Amazon Bedrock（Nova Lite）に載せ替え、判定を「2段構え」に変更しました。

| 指標 | 変更前 | 取り組み後 | 参考: 提供ベースライン |
|---|---|---|---|
| 検知率 | 90.2%（138/153） | **96.1%（147/153）** | 94.1% |
| 誤検知率 | 8.0%（16/201） | 11.9%（24/201） | — |
| 適合率 | 89.6%（138/154） | 86.0%（147/171） | 75.0% |
| F1 | 0.899 | 0.907 | 0.834 |
| コスト（1000件あたり） | $0.25 | $0.29 | $0.475 |

対象は提供データ354件（違反153件・正常201件）。**見逃しは15件 → 6件に半減**し、提供ベースラインに対しては検知率・適合率・コストの3指標すべてで上回りました。一方で誤検知は16件 → 24件に増えており、**再現率側へ運用点を寄せた変更**であることは明記しておきます。

## ② 判定方式の変更点

### 1. Bedrock アダプタ（`lambda/app_inspect/services/bedrock_client.py`）

判定コード（`ViolationDetector`）には手を入れず、OpenAI 互換の薄いアダプタを追加して `handler.py` の組み立てだけを分岐させました（`LLM_PROVIDER`、既定は従来どおり）。

- 構造化出力は Bedrock の tool use で担保（Nova Lite は `outputConfig` に非対応であることを実測で確認）
- `api_key` 属性を持たせないことで、`decisions` モードとの取り違えを早期に失敗させる
- 温度は本番コードではなく評価層で 0.0 に固定（`kw.setdefault`）し、本番の挙動を変えない

### 2. 2段構えの判定（`detection_mode=luna_verify`）

1回目は投稿を読み、`decision`（warn / safe）と「当てはまりそうな条文3件」を同時に出します。実データを見ると、**正解の条文を候補1位に挙げながら safe と判定している例**が目立ちました（dev の見逃し10件中9件）。条文の検索は成功していて、失敗しているのは「選んだ条文に当てはまると認めるか」の判断だけ、という状態です。

そこで、**safe のときだけ**候補1位の条文を渡し、「その条文が禁じる行為を、この投稿は実際に行っているか」を yes / no で確認する段を追加しました。

- 判定ではなく**該当性だけ**を聞くため、safe 側へ逃げる余地がない
- 確認が失敗した場合は1回目の判定をそのまま使う（従来の挙動から悪化させない）
- 既存の `luna` モードは2段目を呼ばないため、**従来モードの挙動は不変**
- 確認用の質問文には「確認・相談・依頼の形になっている投稿は no」を含める。これがないと、規約の話題を扱うだけの投稿を拾ってしまう

### 3. 評価基盤（`evals/`）

同一データ・同一指標で比較するためのスクリプト群を追加しました。

| スクリプト | 役割 |
|---|---|
| `adapt_dataset.py` | 提供データを評価用 JSONL に変換（dev / holdout に固定分割） |
| `run_baseline.py` | 判定を実行して予測を JSONL に記録（追記式・再開可） |
| `eval_report.py` | 言語別・全体の検知率／誤検知率／適合率／F1／コスト |
| `counts_report.py` | 率と件数（TP/FN/FP/TN）を並記 |
| `diff_pred.py` | 2つの予測の差分と McNemar の正確検定 |
| `flap_test.py` | 同一入力の繰り返しによる判定の揺れの確認 |
| `dump_reason.py` | 誤りの構造を伏字モードで出力 |
| `dump_candidates.py` | 1回目が出す候補条文を取得 |
| `probe_verify.py` / `tune_verify.py` | 2段目の質問文を少数ケースで比較 |
| `timing_probe.py` | 判定時間の中央値・95パーセンタイル |
| `sample_gold.py` | 言語で層化した比較用サンプル |

## ③ 評価の実行手順

```bash
pip install -r requirements.txt
pytest tests/                       # 336 passed

export AWS_PROFILE=<your-profile>
aws sso login --profile "$AWS_PROFILE"

# 提供データはリポジトリに含まれないため、手元で変換する
python evals/adapt_dataset.py ...
python evals/run_baseline.py --gold data/eval/dev.jsonl --out reports/pred_dev.jsonl --mode bedrock_verify
python evals/eval_report.py --gold data/eval/dev.jsonl --pred reports/pred_dev.jsonl
python evals/counts_report.py --gold data/eval/dev.jsonl --pred reports/pred_dev.jsonl
```

## ④ 追加した評価用データ

提供データセット（354件）に加えて、**自作の評価セット 26件**を作り、最終コードで1回だけ評価しました（①と「結果」の数値は提供 354件のみの値で、自作分は含みません）。

| 自作 26件の参考値 | 件数 |
|---|---|
| 正解と一致した判定 | 23/26 |
| 検知した違反 | 12/13 |
| 誤検知 | 2/13 |
| 条文の一致（検知した違反のうち） | 4/12 |

- **自作の参考値です。** 件数が少なく、作成もラベル付けも AI が行ったため、統計的な結論は出しません。チューニングにも使っていません
- 条文の一致は、正解の1つと完全に一致したときだけ数えた厳しめの値です。この26件では条文の付け方の良し悪しは判断できません
- データ（`data/eval/self26.jsonl`）は手元だけに置き、コミットしていません
- 配布の追加データ（`PJT04_追加データ.json`、16件）は、既存の354件と 16/16 で重複していたため評価していません

記録: [作成条件と凍結](reports/self26_method.md) / [件数つき集計](reports/counts_self26.md) / [追加データの重複](reports/extra16_overlap.md)

| 任意要件 | 状態 |
|---|---|
| O-1（評価用データの追加） | 一部 — 配布の追加データは重複 16/16／自作 26 件で参考値 23/26（条文一致 4/12）（[重複の記録](reports/extra16_overlap.md)・[作成条件](reports/self26_method.md)・[集計](reports/counts_self26.md)） |

O-2・O-3・O-5 の計測値は [reports/optional_requirements.md](reports/optional_requirements.md) にまとめています。

## ⑤ 特に評価してほしいポイント

- **2段構えにした理由と効果**: 1回目が正解の条文を候補1位に挙げながら safe とする例が見逃しの9割にあったため、判定ではなく該当性だけを yes/no で確認する段を足しました。見逃しは354件全体で15件→6件（dev では10件→3件、採用時の McNemar p=0.016）
- **見逃しを増やしていないこと**: 誤検知は16→24件に増えますが、提供ベースライン（検知0.941／適合0.750）に対しては**検知・適合の両方で上回る**水準に収めています
- **過学習を避けた確認**: holdout 104件は調整に使わず、最終コードで1回だけ計測し直し（それ以前は変更前と旧版で各1回）、dev で見えた改善が holdout で縮小する事実も含めて報告しています
- **棄却した施策を履歴に残していること**: 効果がなかった4施策を `revert` コミットで残しており、試行錯誤の過程が追えます

## 評価設計

- **データ**: 354件を dev 250件 / holdout 104件に固定分割（重複0件を確認）。調整は dev のみ、holdout は調整に使わず、最終コードで1回だけ計測（それ以前は変更前と旧版で各1回）
- **指標**: 検知率・誤検知率・適合率・F1・コスト/1000件。言語別にも出す
- **効果判定**: 同じ投稿に対する2つの判定の比較なので、比率の差ではなく**動いた件数の偏り**で検定する（McNemar の正確検定）。**判定基準は計測前に固定**し、結果を見てから基準を変えない
- **揺れの確認**: 同一プロンプトで dev 250件を2回実行して差分0件。争点18件を3回ずつ実行して全一致（1件のみ7回中1回反転）。境界事例は稀に揺れるため、**効果は安定したケースだけで数える**
- **棄却の記録**: 効果がなかった施策は `revert` コミットで履歴に残す（試行と差し戻しの両方が評価材料になる）

## 結果

| 対象 | 検知率 | 誤検知率 | 適合率 | F1 |
|---|---|---|---|---|
| dev 250件（調整に使用） 変更前 → 後 | 90.9% → **97.3%** | 5.7% → 9.3% | 92.6% → 89.2% | 0.917 → **0.930** |
| holdout 104件（最終コードで1回） 変更前 → 後 | 88.4% → **93.0%** | 13.1% → 18.0% | 82.6% → 78.4% | 0.854 → 0.851 |
| 全体 354件 変更前 → 後 | 90.2% → **96.1%** | 8.0% → 11.9% | 89.6% → 86.0% | 0.899 → **0.907** |

McNemar（dev）: 見逃しは改善7件・悪化0件（p = 0.016）、誤検知は改善0件・悪化5件（p = 0.062）。誤検知の増加は有意水準には届きません。

この検定は2段構えを採用した時点の計測によるもので、**最終コードでは再計算していません**。最終コードの再計測で動いた判定は、dev が誤検知の解消1件・発生1件、holdout が誤検知の解消2件です（[記録](reports/optional_requirements.md#mcnemar-検定の注記)）。

**holdout では dev ほどの改善が出ませんでした。** dev で2段目の質問文を調整した分の楽観が含まれていたためで、この縮小も結果の一部として記載します。

## 棄却した4つの施策

いずれも「1施策1計測」で dev 250件を測り、McNemar で判定しました。

| 施策 | 結果 | 判断 |
|---|---|---|
| 迷う場合に warn へ寄せる文言 | 見逃し 10→9、誤検知 8→14（p = 0.03） | 棄却（誤検知の悪化が有意） |
| 第三者提供の範囲を明記 | 見逃し 10→11、誤検知 8→8 | 棄却 |
| 行為と条文の対応表を追加 | 変化なし | 棄却（既にプロンプトに含まれていた） |
| safe 項目に講座コンテンツの例外を追記 | 見逃し 10→10、誤検知 8→8（p = 1.00） | 棄却（改善6件・悪化6件で相殺） |

## 分かったこと

1. **見逃しの主因は条文検索ではなく判定**。候補1位が正解の例が見逃しの9割にあった。条文を探せていないのではなく、見つけた条文に当てはまると認めていない
2. **プロンプトに文章を足す施策は境界事例しか動かさない**。4回試していずれも有意差が出ず、安定した見逃しは1件も動かなかった
3. **出力の順序が判定を固定している可能性**。1回目は `decision` を最初に書かせているため、safe と書き始めた後に条文が並ぶ。2段目で「判定」ではなく「該当性」だけを聞くと、同じ条文でも結論が変わる

## 限界

- 残る見逃しは dev 3件・holdout 3件。dev の3件のうち1件は**候補生成の段階で正解の条文を外しており**、候補1位を確認する2段目では原理的に拾えない
- 誤検知の増加は「規約の話題そのものを扱う投稿」に集中している。条文の主題に触れているが行為はしていない投稿で、2段目の言い回しでは分離しきれない
- 2段目は候補1位のみを確認する。候補2〜3位まで確認すると再現率は上がる見込みだが、誤検知も増えるため未検証

## データの扱い

提供データおよびその派生物（`data/eval/`、`reports/pred_*.jsonl`、ケース別の判定結果・判定理由を含む計測メモ）は、講座の同意条件に従いリポジトリに含めていません。本 README に記載しているのは集計値のみです。

---

## ディレクトリ構成

```
lecture_slack_inspection/
├── .github/               # GitHub Actions ワークフロー
├── contracts/             # API仕様・スキーマ・テストデータ
│   ├── specs/             # Markdown仕様書
│   ├── schemas/           # JSONスキーマ
│   └── fixtures/          # テスト用JSONフィクスチャ
├── evals/                 # プロンプト評価（promptfoo）
│   └── promptfoo/         # 評価設定・テストケース
├── infra/                 # AWS CDK インフラ定義
│   ├── stacks/            # CDKスタック
│   └── tests/             # インフラテスト
├── lambda/                # Lambda アプリケーション
│   ├── app_alert/         # 警告通知（承認ボタン）
│   ├── app_batch/         # バッチ処理（定期スキャン）
│   ├── app_inspect/       # 投稿検査（Events API）
│   ├── app_oauth/         # OAuth認証
│   ├── app_remind/        # リマインダー通知
│   ├── common/            # 共通モジュール
│   └── Dockerfile         # Lambdaコンテナ定義
├── prompt_engineering/    # プロンプトエンジニアリング
├── tests/                 # テストコード
│   ├── conftest.py        # pytest設定
│   ├── unit/              # ユニットテスト
│   └── integration/       # 統合テスト
├── requirements.txt       # 共通依存
└── README.md              # 本ファイル
```

---

## Lambda アプリケーション一覧

| Lambda | 役割 | トリガー |
|--------|------|----------|
| `app_inspect` | 投稿検査・違反判定 | Slack Events API |
| `app_alert` | 警告通知（承認ボタン） | Slack Interactive |
| `app_remind` | リマインダー送信 | スケジュール |
| `app_batch` | 一括スキャン処理 | スケジュール |
| `app_oauth` | ワークスペース認証 | Slack OAuth |

---

## 詳細ディレクトリ

### `contracts/`
API仕様・スキーマ・テストデータを管理。

| ディレクトリ | 説明 |
|-------------|------|
| `specs/` | Markdown仕様書（Block Kit、Lambda入力） |
| `schemas/` | JSONスキーマ（データ検証） |
| `fixtures/` | テスト用JSONデータ |

### `evals/`
プロンプト評価・改善。

- `promptfoo/`: 評価設定とテストケース
- 評価対象: `lambda/app_inspect/services/data/prompts/`

### `infra/`
AWSインフラ（CDK）。

- `stacks/`: API Gateway、Lambda、IAM定義
- `tests/`: CDKユニットテスト

### `lambda/`
アプリケーションコード（Bot本体）。

#### `app_inspect/` - 投稿検査
| ファイル | 説明 |
|----------|------|
| `handler.py` | Lambdaエントリーポイント |
| `services/inspection_flow.py` | 検出フロー制御 |
| `services/violation_detector.py` | 違反検出 |
| `services/moderation.py` | モデレーション処理 |
| `services/violation_transition.py` | 状態遷移 |
| `components/slack_builder.py` | Slackメッセージ構築 |
| `components/slack_event_parser.py` | イベント解析 |

#### `app_alert/` - 警告通知
| ファイル | 説明 |
|----------|------|
| `handler.py` | Lambdaエントリーポイント |
| `services/actions.py` | ボタンアクション処理 |

#### `app_remind/` - リマインダー
| ファイル | 説明 |
|----------|------|
| `handler.py` | Lambdaエントリーポイント |
| `services/reminder.py` | リマインダーロジック |

#### `app_batch/` - バッチ処理
| ファイル | 説明 |
|----------|------|
| `handler.py` | Lambdaエントリーポイント |
| `services/scanner.py` | スキャンロジック |

#### `app_oauth/` - OAuth認証
| ファイル | 説明 |
|----------|------|
| `handler.py` | Lambdaエントリーポイント |

#### `common/` - 共通モジュール
| ファイル | 説明 |
|----------|------|
| `notion_client.py` | Notion APIクライアント |
| `slack_utils.py` | Slackユーティリティ |
| `template_manager.py` | テンプレート管理 |
| `secret_manager.py` | シークレット管理 |
| `observability.py` | ログ・メトリクス |
| `health.py` | ヘルスチェック |

### `tests/`
テストコード。

| ディレクトリ | 説明 |
|-------------|------|
| `conftest.py` | pytest設定・フィクスチャー |
| `unit/` | ユニットテスト |
| `integration/` | 連携テスト・契約検証 |

---

### プロンプト更新
- 本番: `lambda/app_inspect/services/data/prompts/`
- 評価: `evals/promptfoo/`

### テスト追加
- ユニット: `tests/unit/test_<app>.py`
- 統合: `tests/integration/`
- 契約: `tests/integration/test_a_to_b_flow_contract.py`

### ログ確認
- `lambda/common/observability.py`で構造化ログ
- CloudWatch Logsで参照