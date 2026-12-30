"""「判定できなかった」を違反・違反なしと分けて扱うテスト (ISS-01。投稿は合成文のみ、外部 API はモック)"""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests

from app_inspect.handler import _build_moderation_executor
from app_inspect.services.config import load_config
from app_inspect.services.inspection_flow import handle_edited_message, handle_new_message
from app_inspect.services.models import InspectEvent
from app_inspect.services.moderation import run_moderation
from common.observability import build_context

POST = "合成の投稿本文です"
FAILURE = RuntimeError("LLM is down")
SAFE = {"decision": "safe", "candidates": ["11-xvi"], "reason": "r"}


def _client(*effects):
    """effects は例外か、モデルが返す JSON (dict)"""
    def _effect(e):
        if isinstance(e, Exception):
            return e
        resp = MagicMock()
        resp.choices = [MagicMock()]
        resp.choices[0].message.content = json.dumps(e)
        return resp

    client = MagicMock()
    client.api_key = "sk-test"
    client.chat.completions.create.side_effect = [_effect(e) for e in effects]
    return client


@pytest.fixture
def decisions_down(mocker):
    mocker.patch(
        "app_inspect.services.violation_detector.requests.post",
        side_effect=requests.RequestException("down"),
    )


# --- 判定の結果 ---

@pytest.mark.parametrize("mode", ["llm_score", "luna", "luna_verify", "decisions"])
def test_judge_failure_is_marked(monkeypatch, decisions_down, mode):
    monkeypatch.setenv("DETECTION_MODE", mode)
    result = run_moderation(_client(FAILURE), "test-model", POST)
    assert result.error == "RuntimeError: LLM is down"
    assert result.is_violation is False  # 従来の値は変えない


def test_detector_crash_is_marked(mocker):
    mocker.patch(
        "app_inspect.services.moderation.ViolationDetector", side_effect=ValueError("broken")
    )
    result = run_moderation(MagicMock(), "test-model", POST)
    assert result.error == "ValueError: broken"
    assert result.is_violation is False


@pytest.mark.parametrize(
    "mode, effects, is_violation",
    [
        ("luna", [SAFE], False),
        # 条文選びだけの失敗は、違反かどうかは決まっているので対象外
        ("luna", [{**SAFE, "decision": "warn"}, FAILURE], True),
        ("luna_verify", [SAFE, {"applies": "no", "grounds": "g"}], False),
        # Decisions API が落ちても、予備経路で判定できれば対象外
        ("decisions", [SAFE], False),
    ],
)
def test_determined_result_has_no_error(monkeypatch, decisions_down, mode, effects, is_violation):
    monkeypatch.setenv("DETECTION_MODE", mode)
    result = run_moderation(_client(*effects), "test-model", POST)
    assert result.error is None
    assert result.is_violation is is_violation


@pytest.mark.parametrize(
    "mode, effects",
    [
        # 該当性の確認 (2 段目) の失敗・出力の欠落
        ("luna_verify", [SAFE, FAILURE]),
        ("luna_verify", [SAFE, {}]),
        ("luna_verify", [SAFE, {"grounds": "g"}]),
        ("luna_verify", [SAFE, {"applies": "maybe", "grounds": "g"}]),
        # 1 段目の出力の欠落
        ("luna_verify", [{}]),
        ("luna_verify", [{"candidates": ["11-xvi"], "reason": "r"}]),
        ("luna", [{}]),
        ("luna", [{"decision": "unknown", "candidates": [], "reason": "r"}]),
        ("decisions", [{}]),
    ],
)
def test_missing_output_or_verify_failure_is_marked(monkeypatch, decisions_down, mode, effects):
    """2 段目の失敗や構造化出力の欠落を「違反なし」と確定しない"""
    monkeypatch.setenv("DETECTION_MODE", mode)
    result = run_moderation(_client(*effects), "test-model", POST)
    assert result.error
    assert POST not in result.error
    assert result.is_violation is False


def test_empty_content_is_marked(monkeypatch):
    client = MagicMock()
    client.chat.completions.create.return_value.choices = [MagicMock(message=MagicMock(content=""))]
    monkeypatch.setenv("DETECTION_MODE", "luna_verify")
    assert run_moderation(client, "test-model", POST).error


# --- フラグ ---

@pytest.mark.parametrize(
    "value, expected",
    [(None, False), ("", False), ("false", False), ("1", False), ("true", True), ("TRUE", True)],
)
def test_flag_is_off_unless_true(monkeypatch, mocker, value, expected):
    mocker.patch("app_inspect.services.config.get_secret", return_value="s")
    mocker.patch("app_inspect.services.config.get_parameter_by_name", return_value="p")
    if value is None:
        monkeypatch.delenv("RECORD_DETECTION_FAILURE", raising=False)
    else:
        monkeypatch.setenv("RECORD_DETECTION_FAILURE", value)
    assert load_config("T1").record_detection_failure is expected


# --- 記録 (実際の _moderate を通す) ---

def _run_flow(monkeypatch, mocker, capsys, *, kind, flag, effects):
    monkeypatch.setenv("DETECTION_MODE", "luna")
    mocker.patch("app_inspect.handler._build_llm_client", return_value=_client(*effects))
    context = build_context({}, None, "app_inspect")
    cfg = SimpleNamespace(
        use_mock_openai=False, openai_model="test-model", min_severity_to_alert="low",
        record_detection_failure=flag,
    )
    notion = MagicMock()
    notion.query_workspace_page_id.return_value = None
    notion.find_violation_by_message_ts.return_value = {
        "id": "page-1", "properties": {"対応ステータス": {"select": {"name": "警告済み"}}},
    }
    slack = MagicMock()
    event = InspectEvent(
        kind=kind, team_id="T1", channel_id="C1", user_id="U1", message_ts="111.222", text=POST,
    )
    handle = handle_new_message if kind == "new_message" else handle_edited_message
    response = handle(
        context=context, cfg=cfg, inspect_event=event, slack_client=slack, notion=notion,
        moderate_text=_build_moderation_executor(context, cfg, notion, "T1"),
    )
    assert response == {"statusCode": 200, "body": "ok"}
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.startswith("{")]
    undetermined = [x for x in lines if x.get("result") == "undetermined"]
    failures = [x for x in lines if "DetectionFailure" in x]
    return SimpleNamespace(
        lines=lines, undetermined=undetermined, failures=failures, notion=notion, slack=slack
    )


@pytest.mark.parametrize("kind", ["new_message", "edited_message"])
def test_flag_on_records_failure_in_log_and_metric(monkeypatch, mocker, capsys, kind):
    out = _run_flow(monkeypatch, mocker, capsys, kind=kind, flag=True, effects=[FAILURE])

    assert len(out.undetermined) == 1
    entry = out.undetermined[0]
    assert entry["level"] == "ERROR"
    assert entry["event_kind"] == kind
    assert (entry["channel_id"], entry["message_ts"]) == ("C1", "111.222")
    assert entry["error_message"] == "RuntimeError: LLM is down"
    assert POST not in json.dumps(entry, ensure_ascii=False)
    assert [x["DetectionFailure"] for x in out.failures] == [1]
    assert not [x for x in out.lines if x.get("result") == "not_violation"]
    out.notion.create_violation_log.assert_not_called()


@pytest.mark.parametrize("kind", ["new_message", "edited_message"])
def test_logged_error_message_is_cut_at_200_chars(monkeypatch, mocker, capsys, kind):
    """長い例外の文言は先頭 200 文字だけ残し、後ろに続く入力の抜粋はログに出さない"""
    message = "invalid request " + "x" * 200 + POST
    out = _run_flow(
        monkeypatch, mocker, capsys, kind=kind, flag=True, effects=[RuntimeError(message)]
    )
    entry = out.undetermined[0]
    assert entry["error_message"] == f"RuntimeError: {message}"[:200]
    assert len(entry["error_message"]) == 200
    assert POST not in json.dumps(entry, ensure_ascii=False)


def test_flag_on_failed_edit_does_not_close_violation(monkeypatch, mocker, capsys):
    out = _run_flow(
        monkeypatch, mocker, capsys, kind="edited_message", flag=True, effects=[FAILURE]
    )
    out.notion.mark_closed_by_edit.assert_not_called()


def test_flag_on_successful_edit_still_closes_violation(monkeypatch, mocker, capsys):
    out = _run_flow(monkeypatch, mocker, capsys, kind="edited_message", flag=True, effects=[SAFE])
    out.notion.mark_closed_by_edit.assert_called_once_with("page-1")
    assert not out.undetermined and not out.failures


def test_flag_off_new_message_keeps_current_behavior(monkeypatch, mocker, capsys):
    out = _run_flow(
        monkeypatch, mocker, capsys, kind="new_message", flag=False, effects=[FAILURE]
    )
    assert not out.undetermined and not out.failures
    assert [x for x in out.lines if x.get("result") == "not_violation"]


def test_flag_off_failed_edit_does_not_close_violation(monkeypatch, mocker, capsys):
    """フラグが無効でも、判定に失敗した編集では違反を閉じず、管理者にも返信しない"""
    out = _run_flow(
        monkeypatch, mocker, capsys, kind="edited_message", flag=False, effects=[FAILURE]
    )
    assert not out.undetermined and not out.failures
    assert [x for x in out.lines if x.get("result") == "skipped_undetermined"]
    out.notion.mark_closed_by_edit.assert_not_called()
    out.slack.chat_postMessage.assert_not_called()


def test_flag_off_successful_edit_still_closes_violation(monkeypatch, mocker, capsys):
    out = _run_flow(monkeypatch, mocker, capsys, kind="edited_message", flag=False, effects=[SAFE])
    out.notion.mark_closed_by_edit.assert_called_once_with("page-1")
