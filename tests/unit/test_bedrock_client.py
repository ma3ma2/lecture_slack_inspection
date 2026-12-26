"""`bedrock_client` の単体テスト。

boto3 の bedrock-runtime クライアントはモックする（実APIは呼ばない）。
確認していること:
    - OpenAI 互換の最小インターフェースを満たすか（chat.completions.create → content）
    - response_format(json_schema) が強制 tool use に変換されるか
    - toolUse.input が JSON 文字列として返るか
    - 失敗時に黙って「違反でない」を返さず例外になるか
"""
import json
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError

from app_inspect.services.bedrock_client import (
    BedrockChatClient,
    BedrockOutputError,
    build_tool_config,
    to_converse_messages,
)


def _tool_response(payload: dict, stop_reason: str = "tool_use"):
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [{"toolUse": {"toolUseId": "t1", "name": "emit", "input": payload}}],
            }
        },
        "stopReason": stop_reason,
        "usage": {"inputTokens": 100, "outputTokens": 20, "totalTokens": 120},
    }


def _text_response(text: str, stop_reason: str = "end_turn"):
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
        "stopReason": stop_reason,
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    }


RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "warn_decision_cands",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "decision": {"type": "string", "enum": ["warn", "safe"]},
                "candidates": {"type": "array", "items": {"type": "string", "enum": ["A-1", "A-2"]}},
                "reason": {"type": "string"},
            },
            "required": ["decision", "candidates", "reason"],
            "additionalProperties": False,
        },
    },
}


def _make_client(response=None, side_effect=None, **kwargs):
    rt = MagicMock()
    if side_effect is not None:
        rt.converse.side_effect = side_effect
    else:
        rt.converse.return_value = response
    client = BedrockChatClient(
        model_id="us.amazon.nova-lite-v1:0",
        region_name="us-east-1",
        client=rt,
        sleep=lambda _s: None,
        **kwargs,
    )
    return client, rt


# --- インターフェース -------------------------------------------------------
def test_has_chat_completions_create():
    client, _ = _make_client(_tool_response({"decision": "safe", "candidates": [], "reason": "ok"}))
    resp = client.chat.completions.create(
        model="gpt-6-luna", messages=[{"role": "user", "content": "hi"}], response_format=RESPONSE_FORMAT
    )
    assert resp.choices[0].message.content is not None


def test_does_not_expose_api_key():
    """decisions モードが誤って動かないよう、api_key を持たせない。"""
    client, _ = _make_client(_tool_response({}))
    assert not hasattr(client, "api_key")


# --- 引数の変換 -------------------------------------------------------------
def test_tool_config_forces_tool_choice():
    cfg = build_tool_config(RESPONSE_FORMAT)
    spec = cfg["tools"][0]["toolSpec"]
    assert cfg["toolChoice"] == {"tool": {"name": "warn_decision_cands"}}
    assert spec["name"] == "warn_decision_cands"
    assert spec["inputSchema"]["json"]["additionalProperties"] is False


def test_tool_config_drops_openai_only_keys():
    cfg = build_tool_config(RESPONSE_FORMAT)
    schema = cfg["tools"][0]["toolSpec"]["inputSchema"]["json"]
    assert "$schema" not in schema
    assert "strict" not in schema


def test_tool_config_returns_none_without_json_schema():
    assert build_tool_config(None) is None
    assert build_tool_config({"type": "json_object"}) is None


def test_system_message_is_split_out():
    system, msgs = to_converse_messages(
        [{"role": "system", "content": "You are a judge."}, {"role": "user", "content": "hello"}]
    )
    assert system == ["You are a judge."]
    assert msgs == [{"role": "user", "content": [{"text": "hello"}]}]


def test_request_shape_matches_converse_api():
    client, rt = _make_client(_tool_response({"decision": "safe", "candidates": [], "reason": "ok"}))
    client.chat.completions.create(
        model="gpt-6-luna", messages=[{"role": "user", "content": "hi"}], response_format=RESPONSE_FORMAT
    )
    kwargs = rt.converse.call_args.kwargs
    assert kwargs["modelId"] == "us.amazon.nova-lite-v1:0"  # judge_model ではなくアダプタの設定
    assert kwargs["messages"] == [{"role": "user", "content": [{"text": "hi"}]}]
    assert kwargs["inferenceConfig"] == {"maxTokens": 2048, "temperature": 0.0}
    assert kwargs["toolConfig"]["toolChoice"] == {"tool": {"name": "warn_decision_cands"}}


def test_bedrock_model_id_from_caller_is_respected():
    client, rt = _make_client(_tool_response({}))
    client.chat.completions.create(
        model="us.amazon.nova-micro-v1:0",
        messages=[{"role": "user", "content": "hi"}],
        response_format=RESPONSE_FORMAT,
    )
    assert rt.converse.call_args.kwargs["modelId"] == "us.amazon.nova-micro-v1:0"


# --- 応答の変換 -------------------------------------------------------------
def test_tool_use_input_becomes_json_string():
    payload = {"decision": "warn", "candidates": ["A-1"], "reason": "NG表現"}
    client, _ = _make_client(_tool_response(payload))
    resp = client.chat.completions.create(
        model="gpt-6-luna", messages=[{"role": "user", "content": "hi"}], response_format=RESPONSE_FORMAT
    )
    content = resp.choices[0].message.content
    assert json.loads(content) == payload
    assert resp.usage.prompt_tokens == 100
    assert resp.stop_reason == "tool_use"


def test_plain_text_without_response_format_is_returned_as_is():
    client, _ = _make_client(_text_response("こんにちは"))
    resp = client.chat.completions.create(model="gpt-6-luna", messages=[{"role": "user", "content": "hi"}])
    assert resp.choices[0].message.content == "こんにちは"


# --- 失敗時の扱い -----------------------------------------------------------
def test_no_tool_use_raises_instead_of_silent_safe():
    client, _ = _make_client(_text_response('{"decision": "safe"}', stop_reason="end_turn"))
    with pytest.raises(BedrockOutputError):
        client.chat.completions.create(
            model="gpt-6-luna", messages=[{"role": "user", "content": "hi"}], response_format=RESPONSE_FORMAT
        )


def test_max_tokens_truncation_raises():
    client, _ = _make_client(_tool_response({"decision": "warn"}, stop_reason="max_tokens"))
    with pytest.raises(BedrockOutputError):
        client.chat.completions.create(
            model="gpt-6-luna", messages=[{"role": "user", "content": "hi"}], response_format=RESPONSE_FORMAT
        )


def test_throttling_is_retried_then_succeeds():
    throttling = ClientError(
        {"Error": {"Code": "ThrottlingException", "Message": "slow down"}}, "Converse"
    )
    client, rt = _make_client(side_effect=[throttling, _tool_response({"decision": "safe", "candidates": [], "reason": "ok"})])
    resp = client.chat.completions.create(
        model="gpt-6-luna", messages=[{"role": "user", "content": "hi"}], response_format=RESPONSE_FORMAT
    )
    assert rt.converse.call_count == 2
    assert json.loads(resp.choices[0].message.content)["decision"] == "safe"


def test_non_retryable_error_propagates_immediately():
    denied = ClientError({"Error": {"Code": "AccessDeniedException", "Message": "no"}}, "Converse")
    client, rt = _make_client(side_effect=denied)
    with pytest.raises(ClientError):
        client.chat.completions.create(
            model="gpt-6-luna", messages=[{"role": "user", "content": "hi"}], response_format=RESPONSE_FORMAT
        )
    assert rt.converse.call_count == 1
