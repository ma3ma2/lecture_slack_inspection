"""A-13: luna / luna_verify の確信度・重大度に、モデルの答えを使う"""
import json
from types import SimpleNamespace

import pytest

from app_inspect.services.moderation import run_moderation

WARN = {"decision": "warn", "candidates": ["11-x"], "reason": "r"}
SAFE = {"decision": "safe", "candidates": ["11-x"], "reason": "r"}
APPLIES = {"applies": "yes", "grounds": "g"}


def _article(**extra):
    return {"article_id": "11-x", "reason": "r", **extra}


def _run(monkeypatch, mode, *responses):
    calls, queue = [], list(responses)

    def create(**kwargs):
        calls.append(kwargs)
        response = queue.pop(0)
        if isinstance(response, Exception):
            raise response
        message = SimpleNamespace(content=json.dumps(response))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setenv("DETECTION_MODE", mode)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return run_moderation(client, "m", "合成の投稿"), calls


@pytest.mark.parametrize("mode, steps", [
    ("luna", [WARN]), ("luna_verify", [WARN]), ("luna_verify", [SAFE, APPLIES]),
])
@pytest.mark.parametrize("confidence, severity", [(0.95, "high"), (0.6, "medium"), (0.3, "low"), (1, "high")])
def test_severity_follows_model_confidence(monkeypatch, mode, steps, confidence, severity):
    result, _ = _run(monkeypatch, mode, *steps, _article(confidence=confidence))
    assert result.is_violation is True
    assert (result.confidence, result.severity) == (confidence, severity)


@pytest.mark.parametrize("steps", [[WARN], [SAFE, APPLIES]])
@pytest.mark.parametrize("last", [
    _article(), _article(confidence=85), _article(confidence="high"), _article(confidence=True),
    RuntimeError("throttled"),
])
def test_missing_confidence_stays_high(monkeypatch, steps, last):
    """確信度を得られなくても違反のまま high にし、通知の下限で落とさないこと"""
    result, _ = _run(monkeypatch, "luna_verify", *steps, last)
    assert result.is_violation is True
    assert result.error is None
    assert (result.confidence, result.severity) == (0.8, "high")
    assert result.article_id == "11-x"


def test_confidence_is_not_asked_while_deciding(monkeypatch):
    """違反かどうかを決める段の出力形式は変えないこと（判定に影響させない）"""
    _, calls = _run(monkeypatch, "luna_verify", SAFE, APPLIES, _article(confidence=0.9))
    schemas = [c["response_format"]["json_schema"]["schema"]["properties"] for c in calls]
    assert ["confidence" in s for s in schemas] == [False, False, True]
