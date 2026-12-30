"""Amazon Bedrock (Nova) を OpenAI クライアント互換で使うためのアダプタ

なぜアダプタか:
    `ViolationDetector` は `chat.completions.create(...) -> choices[0].message.content`
    という OpenAI の最小インターフェースしか使っていない。したがって
    「見た目が同じクライアント」を用意すれば、判定ロジックを1行も変えずに
    モデルだけを Bedrock に差し替えられる。

構造化出力について:
    Nova Lite は `outputConfig`（Converse API の構造化出力）に非対応。
    代わりに tool use を使い、`inputSchema` に JSON Schema を渡したうえで
    `toolChoice` でそのツール呼び出しを強制する。返ってくる `toolUse.input` は
    パース済みの辞書なので、JSON文字列のパース失敗が起きない。
    外側には JSON 文字列として返す（OpenAI 互換を保つため）。

失敗時の扱い:
    構造化出力が得られない場合（打ち切り・ツール未使用）は
    `BedrockOutputError` を送出する。「違反でない」に黙って倒さない。
    呼び出し側（`ViolationDetector`）は既存どおり例外を捕捉して
    `is_violation=False` ＋ 理由にエラーを残す。

時間の上限:
    botocore の既定（読み取り 60 秒・内部で再試行）では Lambda A の上限 30 秒を超え、
    例外処理の前に強制終了される。読み取りを短くし、再試行はこのアダプタだけで行う。
    `time_budget_seconds` を渡すと、合計時間に収まらない呼び出しを始めずに例外にする。
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from types import SimpleNamespace
from typing import Any, Optional

import boto3
from botocore.config import Config
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    ConnectionClosedError,
    ConnectTimeoutError,
    EndpointConnectionError,
)

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "us.amazon.nova-lite-v1:0"
DEFAULT_MAX_TOKENS = 2048
DEFAULT_TEMPERATURE = 0.0
MAX_ATTEMPTS = 3
RETRY_BASE_SECONDS = 1.0
CONNECT_TIMEOUT_SECONDS = 2
# 違反かどうかは最大 2 回の呼び出しで決まる。2 回とも上限まで待っても Lambda A の 30 秒に収まる値にする。
# luna_verify で違反に転じたときの 3 回目（確信度）は、合計時間に収まらなければ呼ばれず既定値になる
READ_TIMEOUT_SECONDS = 8
TOOL_NAME_FALLBACK = "emit_structured_output"
TOOL_DESCRIPTION = "判定結果を構造化して返すためのツール。必ず1回だけ呼び出すこと。"

_RETRYABLE_CODES = {
    "ThrottlingException",
    "TooManyRequestsException",
    "ServiceUnavailableException",
    "InternalServerException",
}
# 読み取りのタイムアウトは時間を使い切っているので再試行しない
_RETRYABLE_ERRORS = (ConnectTimeoutError, EndpointConnectionError, ConnectionClosedError)
_TOOL_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]")
_UNSUPPORTED_SCHEMA_KEYS = ("$schema", "strict")


class BedrockOutputError(RuntimeError):
    """構造化出力が得られなかったことを表す。"""


class BedrockTimeBudgetError(RuntimeError):
    """合計時間の上限に収まらないため、呼び出しをやめたことを表す。"""


def _sanitize_tool_name(name: str) -> str:
    cleaned = _TOOL_NAME_RE.sub("_", (name or "").strip()) or TOOL_NAME_FALLBACK
    return cleaned[:64]


def _strip_unsupported(schema: Any) -> Any:
    """OpenAI 固有のキーを落とす。ネストした部分はそのまま残す。"""
    if isinstance(schema, dict):
        return {
            k: _strip_unsupported(v)
            for k, v in schema.items()
            if k not in _UNSUPPORTED_SCHEMA_KEYS
        }
    if isinstance(schema, list):
        return [_strip_unsupported(v) for v in schema]
    return schema


def build_tool_config(response_format: Optional[dict]) -> Optional[dict]:
    """OpenAI の response_format(json_schema) を Converse の toolConfig に変換する。"""
    if not response_format or response_format.get("type") != "json_schema":
        return None
    spec = response_format.get("json_schema") or {}
    name = _sanitize_tool_name(spec.get("name") or TOOL_NAME_FALLBACK)
    schema = spec.get("schema") or {"type": "object", "properties": {}}
    return {
        "tools": [
            {
                "toolSpec": {
                    "name": name,
                    "description": TOOL_DESCRIPTION,
                    "inputSchema": {"json": _strip_unsupported(schema)},
                }
            }
        ],
        # 必ずこのツールを呼ばせる（テキストで逃げられないようにする）
        "toolChoice": {"tool": {"name": name}},
    }


def to_converse_messages(messages: list[dict]) -> tuple[list[str], list[dict]]:
    """OpenAI 形式の messages を Converse 形式へ。system は別引数に分離する。"""
    system_parts: list[str] = []
    converted: list[dict] = []
    for m in messages or []:
        role = m.get("role")
        content = m.get("content")
        if isinstance(content, list):
            # OpenAI のマルチパート形式はテキストだけ拾う
            text = "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        elif isinstance(content, str):
            text = content
        else:
            text = json.dumps(content, ensure_ascii=False)

        if role == "system":
            system_parts.append(text)
            continue
        if role not in ("user", "assistant"):
            logger.warning("Unsupported role skipped: %s", role)
            continue
        converted.append({"role": role, "content": [{"text": text}]})
    return system_parts, converted


class _Completions:
    """`client.chat.completions.create(...)` の受け口。"""

    def __init__(self, adapter: "BedrockChatClient") -> None:
        self._adapter = adapter

    def create(
        self,
        *,
        model: Optional[str] = None,
        messages: list[dict],
        response_format: Optional[dict] = None,
        **kwargs: Any,
    ) -> SimpleNamespace:
        return self._adapter.invoke(
            model=model,
            messages=messages,
            response_format=response_format,
        )


class BedrockChatClient:
    """OpenAI クライアント互換の最小実装（chat.completions.create のみ）。

    `api_key` 属性は意図的に持たない。Decisions API 経路（`_judge_by_decisions`）は
    `self.client.api_key` を直接参照するため、属性が無ければ早期に失敗する。
    これは「Bedrock では decisions モードが使えない」ことを実行時に示す安全装置。
    """

    def __init__(
        self,
        model_id: Optional[str] = None,
        region_name: Optional[str] = None,
        *,
        client: Any = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        max_attempts: int = MAX_ATTEMPTS,
        sleep: Any = time.sleep,
        time_budget_seconds: Optional[float] = None,
        clock: Any = time.monotonic,
    ) -> None:
        self.model_id = model_id or os.getenv("BEDROCK_MODEL_ID") or DEFAULT_MODEL_ID
        self.region_name = region_name or os.getenv("AWS_REGION") or "us-east-1"
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_attempts = max(1, max_attempts)
        self._sleep = sleep
        self._clock = clock
        # 上限はこのクライアントの全呼び出しの合計。1 投稿ごとに作り直す前提で使う
        self._deadline = None if time_budget_seconds is None else clock() + time_budget_seconds
        self._client = client or boto3.client(
            "bedrock-runtime",
            region_name=self.region_name,
            config=Config(
                connect_timeout=CONNECT_TIMEOUT_SECONDS,
                read_timeout=READ_TIMEOUT_SECONDS,
                retries={"total_max_attempts": 1},
            ),
        )
        self.chat = SimpleNamespace(completions=_Completions(self))

    # -- 内部 ---------------------------------------------------------------
    def _resolve_model(self, requested: Optional[str]) -> str:
        """呼び出し側が Bedrock のモデルIDを渡した場合だけ尊重する。

        `ViolationDetector` は `judge_model`（例: "gpt-6-luna"）を渡してくるので、
        そのまま使うと壊れる。Bedrock のモデルIDらしい値のみ採用する。
        """
        if requested and (":" in requested or requested.startswith("amazon.")):
            return requested
        return self.model_id

    def _fits_in_budget(self, wait: float = 0.0) -> bool:
        """wait 秒待ってから 1 回呼び、上限まで待たされても、合計時間に収まるか。"""
        if self._deadline is None:
            return True
        worst = wait + CONNECT_TIMEOUT_SECONDS + READ_TIMEOUT_SECONDS
        return self._clock() + worst <= self._deadline

    def _invoke(self, request: dict) -> dict:
        if not self._fits_in_budget():
            raise BedrockTimeBudgetError("Bedrock を呼ぶ時間が残っていない")
        attempt = 0
        while True:
            attempt += 1
            try:
                return self._client.converse(**request)
            except (ClientError, *_RETRYABLE_ERRORS) as e:
                if isinstance(e, ClientError):
                    code = getattr(e, "response", {}).get("Error", {}).get("Code", "")
                    retryable = code in _RETRYABLE_CODES
                else:
                    code, retryable = type(e).__name__, True
                wait = RETRY_BASE_SECONDS * (2 ** (attempt - 1))
                if retryable and attempt < self.max_attempts and self._fits_in_budget(wait):
                    logger.warning("Bedrock %s: retry %d/%d in %.1fs", code, attempt, self.max_attempts, wait)
                    self._sleep(wait)
                    continue
                raise

    # -- 公開 ---------------------------------------------------------------
    def invoke(
        self,
        *,
        model: Optional[str] = None,
        messages: list[dict],
        response_format: Optional[dict] = None,
    ) -> SimpleNamespace:
        model_id = self._resolve_model(model)
        system_parts, converse_messages = to_converse_messages(messages)

        request: dict[str, Any] = {
            "modelId": model_id,
            "messages": converse_messages,
            "inferenceConfig": {
                "maxTokens": self.max_tokens,
                "temperature": self.temperature,
            },
        }
        if system_parts:
            request["system"] = [{"text": "\n".join(system_parts)}]

        tool_config = build_tool_config(response_format)
        if tool_config:
            request["toolConfig"] = tool_config

        response = self._invoke(request)
        stop_reason = response.get("stopReason")
        blocks = (response.get("output") or {}).get("message", {}).get("content") or []
        usage = response.get("usage") or {}

        if tool_config:
            if stop_reason == "max_tokens":
                raise BedrockOutputError(
                    f"構造化出力が打ち切られた (stopReason={stop_reason}, "
                    f"outputTokens={usage.get('outputTokens')})"
                )
            tool_use = next((b["toolUse"] for b in blocks if "toolUse" in b), None)
            if not tool_use:
                raise BedrockOutputError(
                    f"toolUse が返らなかった (stopReason={stop_reason})"
                )
            content = json.dumps(tool_use.get("input") or {}, ensure_ascii=False)
        else:
            content = "".join(b.get("text", "") for b in blocks if "text" in b)
            if stop_reason == "max_tokens":
                logger.warning("Bedrock output truncated (max_tokens)")

        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(role="assistant", content=content))],
            usage=SimpleNamespace(
                prompt_tokens=usage.get("inputTokens", 0),
                completion_tokens=usage.get("outputTokens", 0),
                total_tokens=usage.get("totalTokens", 0),
            ),
            model=model_id,
            stop_reason=stop_reason,
        )


def build_client_from_env() -> BedrockChatClient:
    """環境変数から組み立てる（handler から使う）。"""
    return BedrockChatClient(
        model_id=os.getenv("BEDROCK_MODEL_ID"),
        region_name=os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION"),
    )
