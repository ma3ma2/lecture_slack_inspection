"""条文を1つに絞る段の優先順位ルールのテスト (投稿は合成文のみ、LLM はモック)"""
import json
from unittest.mock import MagicMock

import pytest

from app_inspect.services.violation_detector import ViolationDetector

RULE_HEADING = "## 複数の条文に当たる場合"
POST = "合成の投稿です。新しいビジネスの説明会に参加しませんか"


def _resp(payload: dict) -> MagicMock:
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = json.dumps(payload)
    return resp


def _run(mode: str, *payloads: dict):
    client = MagicMock()
    client.chat.completions.create.side_effect = [_resp(p) for p in payloads]
    detector = ViolationDetector(client, "test-model", detection_mode=mode)
    result = detector.detect(POST)
    calls = [c.kwargs for c in client.chat.completions.create.call_args_list]
    return result, calls


def _warn(*candidates: str) -> dict:
    return {"decision": "warn", "candidates": list(candidates), "reason": "r"}


@pytest.mark.parametrize("mode", ["luna", "luna_verify"])
@pytest.mark.parametrize("specific_id", ["11-v", "11-x"])
def test_article_choice_prompt_prefers_specific_article(mode, specific_id):
    result, calls = _run(
        mode, _warn("11-xiii", specific_id), {"article_id": specific_id, "reason": "r"}
    )

    assert len(calls) == 2
    prompt = calls[1]["messages"][0]["content"]
    rule = prompt[prompt.index(RULE_HEADING) : prompt.index("## 投稿内容")]
    assert "11-xiii" in rule
    assert specific_id in rule
    # ルールは投稿より前にあり、投稿は原文のまま渡る
    assert POST in prompt[prompt.index("## 投稿内容") :]
    assert result.is_violation is True
    assert result.article_id == specific_id


def test_rule_does_not_reach_verdict_step():
    """違反/安全を決める1段目には優先順位ルールを混ぜない (判定に影響させない)"""
    _, calls = _run("luna", _warn("11-xiii"), {"article_id": "11-xiii", "reason": "r"})
    assert RULE_HEADING not in calls[0]["messages"][0]["content"]


def test_rule_does_not_reach_verify_step():
    """safe のあとの確認の段にも優先順位ルールは入らない"""
    _, calls = _run(
        "luna_verify",
        {"decision": "safe", "candidates": ["11-v"], "reason": "r"},
        {"applies": "no", "grounds": "g"},
    )
    assert len(calls) == 2
    assert all(RULE_HEADING not in c["messages"][0]["content"] for c in calls)


def test_choices_stay_limited_to_candidates():
    """ルールに名前が出る条文でも、候補に無ければ選べない"""
    _, calls = _run(
        "luna", _warn("11-xiii", "11-xvi"), {"article_id": "11-xiii", "reason": "r"}
    )
    schema = calls[1]["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["article_id"]["enum"] == ["11-xiii", "11-xvi"]
