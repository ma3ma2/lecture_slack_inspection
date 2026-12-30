"""Bedrock の呼び出しが Lambda A の上限 30 秒に収まることのテスト (ISS-02 の Bedrock 版)"""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError, EndpointConnectionError, ReadTimeoutError

from app_inspect import handler
from app_inspect.services import bedrock_client as bc
from app_inspect.services.moderation import run_moderation

LAMBDA_TIMEOUT_SECONDS = 30  # infra_stack.py の Lambda A
WORST_CALL = bc.CONNECT_TIMEOUT_SECONDS + bc.READ_TIMEOUT_SECONDS
MESSAGES = [{"role": "user", "content": "合成の投稿"}]
THROTTLED = ClientError({"Error": {"Code": "ThrottlingException", "Message": "x"}}, "Converse")
READ_TIMEOUT = ReadTimeoutError(endpoint_url="https://example.invalid")
UNREACHABLE = EndpointConnectionError(endpoint_url="https://example.invalid")


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def _client(steps, budget):
    """steps は (かかる秒数, 例外 or None=成功)"""
    clock = _Clock()
    remaining = list(steps)

    def _converse(**_kwargs):
        seconds, error = remaining.pop(0)
        clock.advance(seconds)
        if error:
            raise error
        return {"output": {"message": {"content": [{"text": "ok"}]}}, "stopReason": "end_turn"}

    runtime = MagicMock()
    runtime.converse.side_effect = _converse
    client = bc.BedrockChatClient(
        client=runtime, sleep=clock.advance, clock=clock, time_budget_seconds=budget
    )
    return client, runtime, clock


def test_boto_client_has_short_timeouts_and_no_hidden_retries():
    config = bc.BedrockChatClient(region_name="us-east-1")._client.meta.config
    assert config.read_timeout == bc.READ_TIMEOUT_SECONDS < LAMBDA_TIMEOUT_SECONDS
    assert config.connect_timeout == bc.CONNECT_TIMEOUT_SECONDS
    assert config.retries["total_max_attempts"] == 1


def test_two_slowest_calls_fit_in_budget_and_lambda_timeout():
    """判定 1 件の 2 回の呼び出しが、どちらも上限まで待たされても収まる"""
    assert 2 * WORST_CALL <= handler.MAX_LLM_BUDGET_SECONDS
    assert (
        handler.MAX_LLM_BUDGET_SECONDS + handler.RESERVED_SECONDS_AFTER_LLM
        <= LAMBDA_TIMEOUT_SECONDS
    )


def test_read_timeout_is_not_retried():
    client, runtime, _ = _client([(WORST_CALL, READ_TIMEOUT)], budget=None)
    with pytest.raises(ReadTimeoutError):
        client.invoke(messages=MESSAGES)
    assert runtime.converse.call_count == 1


def test_connection_error_is_retried():
    client, runtime, _ = _client([(0, UNREACHABLE), (1, None)], budget=22)
    client.invoke(messages=MESSAGES)
    assert runtime.converse.call_count == 2


def test_retry_stops_when_it_would_exceed_budget():
    client, runtime, clock = _client([(1, THROTTLED), (1, None)], budget=WORST_CALL + 1)
    with pytest.raises(ClientError):
        client.invoke(messages=MESSAGES)
    assert runtime.converse.call_count == 1
    assert clock.now <= WORST_CALL + 1


def test_call_is_not_started_without_enough_time():
    client, runtime, _ = _client([], budget=WORST_CALL - 1)
    with pytest.raises(bc.BedrockTimeBudgetError):
        client.invoke(messages=MESSAGES)
    runtime.converse.assert_not_called()


def test_budget_is_shared_between_calls():
    client, runtime, clock = _client([(5, None), (5, None)], budget=WORST_CALL + 5)
    client.invoke(messages=MESSAGES)
    client.invoke(messages=MESSAGES)
    with pytest.raises(bc.BedrockTimeBudgetError):
        client.invoke(messages=MESSAGES)
    assert runtime.converse.call_count == 2


@pytest.mark.parametrize("error", [READ_TIMEOUT, None])
def test_timeout_and_budget_shortage_are_undetermined(monkeypatch, error):
    """タイムアウトも時間切れも、例外処理を通って判定不能になる (強制終了にならない)"""
    monkeypatch.setenv("DETECTION_MODE", "luna_verify")
    budget = 22 if error else 0
    client, _, _ = _client([(WORST_CALL, error)], budget=budget)
    result = run_moderation(client, "test-model", "合成の投稿")
    assert result.error
    assert result.is_violation is False


@pytest.mark.parametrize(
    "remaining_ms, expected",
    [(30_000, 22.0), (20_000, 12.0), (5_000, -3.0)],
)
def test_budget_follows_remaining_lambda_time(remaining_ms, expected):
    context = SimpleNamespace(get_remaining_time_in_millis=lambda: remaining_ms)
    assert handler._llm_budget_seconds(context) == expected


@pytest.mark.parametrize("context", [None, {}, MagicMock()])
def test_budget_without_lambda_context_uses_maximum(context):
    assert handler._llm_budget_seconds(context) == handler.MAX_LLM_BUDGET_SECONDS


def test_handler_passes_budget_to_bedrock_client(mocker):
    cls = mocker.patch("app_inspect.services.bedrock_client.BedrockChatClient")
    cfg = SimpleNamespace(llm_provider="bedrock", bedrock_model_id="m:0", aws_region="us-east-1")
    context = SimpleNamespace(get_remaining_time_in_millis=lambda: 20_000)
    handler._build_llm_client(cfg, context)
    assert cls.call_args.kwargs["time_budget_seconds"] == 12.0
