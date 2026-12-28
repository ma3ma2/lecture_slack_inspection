#!/usr/bin/env python3
"""Bedrock 疎通確認スクリプト（M-3 の前段）

前提: 使う SSO プロファイルでログイン済みであること。
    aws sso login --use-device-code --profile <your-profile>
    PowerShell: $env:AWS_PROFILE="<your-profile>"

確認すること:
  1. AWS の認証が通るか
  2. そのリージョンで Nova 系モデルが見えるか
  3. converse で 1 回呼べるか
  4. 構造化出力（outputConfig）が使えるか      → Nova Lite は非対応（実測済み）
  5. tool use（toolConfig + 強制 toolChoice）が使えるか ← 構造化出力の代替経路

結果の意味:
  [4] が NG でも問題ない。[5] が通れば、JSONスキーマで縛った構造化出力が実現できる。
"""
from __future__ import annotations

import argparse
import json
import os
import time

import boto3
from botocore.exceptions import BotoCoreError, ClientError

DEFAULT_MODEL = "us.amazon.nova-lite-v1:0"

PROBE_TEXT = 'Reply with JSON only: {"ok": true}'
PROBE_MESSAGES = [{"role": "user", "content": [{"text": PROBE_TEXT}]}]

SCHEMA_TEXT = '{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}'

OUTPUT_CONFIG_VARIANTS = [
    ("jsonSchema",
     {"textFormat": {"type": "json_schema", "jsonSchema": {"schema": SCHEMA_TEXT}}}),
    ("structure",
     {"textFormat": {"type": "json_schema",
                     "structure": {"jsonSchema": {"schema": SCHEMA_TEXT}}}}),
    ("structured",
     {"textFormat": {"type": "structured",
                     "structure": {"jsonSchema": {"schema": SCHEMA_TEXT}}}}),
]

# ---- tool use プローブ ------------------------------------------------------
# 判定タスクに近い形（enum で値を縛る）で試す。enum が守られるかも見る。
TOOL_NAME = "emit_judgement"
TOOL_SPEC = {
    "toolSpec": {
        "name": TOOL_NAME,
        "description": "Slack投稿の判定結果を出力する。必ずこのツールを1回だけ呼ぶこと。",
        "inputSchema": {
            "json": {
                "type": "object",
                "properties": {
                    "decision": {"type": "string", "enum": ["violation", "ok"]},
                    "article_id": {"type": "string",
                                   "enum": ["A-001", "A-002", "NONE"]},
                    "confidence": {"type": "number"},
                    "reason": {"type": "string"},
                },
                "required": ["decision", "article_id", "confidence", "reason"],
            }
        },
    }
}
TOOL_PROMPT = (
    "次の投稿を判定してください: 「明日の会議は10時からです。資料は共有フォルダに置きました。」\n"
    "emit_judgement ツールを1回だけ呼び出して結果を返してください。"
)
TOOL_MESSAGES = [{"role": "user", "content": [{"text": TOOL_PROMPT}]}]


def _base_model_id(model_id: str) -> str:
    """推論プロファイル接頭辞（us. / apac. / eu. / jp.）を落とす。"""
    base = model_id.split("/")[-1]
    for prefix in ("us.", "apac.", "eu.", "jp."):
        if base.startswith(prefix):
            return base[len(prefix):]
    return base


def _err_code(e: Exception) -> str:
    return getattr(e, "response", {}).get("Error", {}).get("Code", type(e).__name__)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", default=None)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    session = boto3.session.Session()
    region = args.region or session.region_name or "us-east-1"
    profile = os.environ.get("AWS_PROFILE") or os.environ.get("AWS_DEFAULT_PROFILE") or "(未設定)"
    print(f"[1] region={region}  model={args.model}  profile={profile}")

    # --- 認証 -------------------------------------------------------------
    try:
        ident = session.client("sts", region_name=region).get_caller_identity()
        print(f"    認証OK: Account={ident.get('Account')}")
    except (ClientError, BotoCoreError) as e:
        print(f"    認証NG: {e}")
        print("    → SSO のログインとプロファイル指定を確認してください")
        print("      aws sso login --use-device-code --profile <your-profile>")
        print('      PowerShell: $env:AWS_PROFILE="<your-profile>"')
        return 1

    # --- モデル一覧 --------------------------------------------------------
    try:
        ms = session.client("bedrock", region_name=region).list_foundation_models(byProvider="amazon")
        nova = sorted(m["modelId"] for m in ms.get("modelSummaries", []) if "nova" in m["modelId"])
        print(f"[2] 利用可能なNova: {nova if nova else '（見つからない＝モデルアクセス未申請の可能性）'}")
        base = _base_model_id(args.model)
        if nova and base not in nova:
            print(f"    ⚠️ {base} が一覧に無い。モデルアクセスを確認してください")
    except (ClientError, BotoCoreError) as e:
        print(f"[2] モデル一覧の取得に失敗（権限なしの場合は想定内）: {_err_code(e)}")

    rt = session.client("bedrock-runtime", region_name=region)
    base_req = {
        "modelId": args.model,
        "messages": PROBE_MESSAGES,
        "inferenceConfig": {"maxTokens": 100, "temperature": 0},
    }

    # --- converse ----------------------------------------------------------
    t0 = time.time()
    try:
        r = rt.converse(**base_req)
        dt = (time.time() - t0) * 1000
        text = r["output"]["message"]["content"][0]["text"]
        print(f"[3] converse OK ({dt:.0f}ms): {text[:160]!r}")
        print(f"    usage={r.get('usage')}  stopReason={r.get('stopReason')}")
    except (ClientError, BotoCoreError) as e:
        code = _err_code(e)
        print(f"[3] converse NG: {code}: {str(e)[:300]}")
        return 1

    # --- outputConfig（構造化出力）の可否 ----------------------------------
    print("[4] outputConfig の対応を確認（失敗しても問題ありません）")
    for name, cfg in OUTPUT_CONFIG_VARIANTS:
        try:
            r = rt.converse(**base_req, outputConfig=cfg)
            text = r["output"]["message"]["content"][0]["text"]
            print(f"    ✅ {name}: 動作  text={text[:80]!r}")
            break
        except (ClientError, BotoCoreError) as e:
            msg = str(e).split("\n")[0][:150]
            print(f"    ❌ {name}: {msg}")

    # --- tool use（強制 toolChoice）の可否 ---------------------------------
    print("[5] tool use（toolConfig + 強制 toolChoice）の対応を確認")
    tool_req = {
        "modelId": args.model,
        "messages": TOOL_MESSAGES,
        "inferenceConfig": {"maxTokens": 400, "temperature": 0},
        "toolConfig": {
            "tools": [TOOL_SPEC],
            "toolChoice": {"tool": {"name": TOOL_NAME}},
        },
    }
    tool_ok = False
    t0 = time.time()
    try:
        r = rt.converse(**tool_req)
        dt = (time.time() - t0) * 1000
        blocks = r["output"]["message"]["content"]
        kinds = [list(b.keys())[0] for b in blocks]
        print(f"    stopReason={r.get('stopReason')}  ブロック={kinds}  ({dt:.0f}ms)")
        print(f"    usage={r.get('usage')}")
        tool_use = next((b["toolUse"] for b in blocks if "toolUse" in b), None)
        if tool_use:
            print(f"    toolUse.name={tool_use.get('name')}")
            print(f"    toolUse.input={json.dumps(tool_use.get('input'), ensure_ascii=False)}")
            tool_ok = True
        else:
            print(f"    テキストが返った（ツール未使用）: {blocks[0].get('text', '')[:200]!r}")
    except (ClientError, BotoCoreError) as e:
        print(f"    ❌ toolConfig NG: {_err_code(e)}: {str(e)[:250]}")

    # --- まとめ ------------------------------------------------------------
    print()
    if tool_ok:
        print("結論: tool use が使える → 判定結果を JSONスキーマで縛れる（enum も効く可能性が高い）")
        print("      実装: bedrock_client.py 内で toolConfig を組み立て、toolUse.input を JSON文字列にして返す")
        print("      確認: 上の input を見て、enum の外の値が出ていないこと・confidence が数値であること")
    else:
        print("結論: tool use も不可 → プロンプトでJSON指定＋頑健なパースで実装する")
        print("      パース失敗を『違反でない』と扱うと取りこぼしになる（O-4と接続）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
