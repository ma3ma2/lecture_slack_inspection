"""Lambda B の失敗の伝播・状態の確認・記録だけの再試行 (ISS-12・14)"""
import json
from unittest.mock import MagicMock

import pytest

from app_alert.handler import lambda_handler
from app_alert.services import actions
from app_alert.services.actions import (
    handle_approve_violation,
    handle_close_violation,
    handle_dismiss_violation,
    handle_retry_record,
    handle_rewarn_violation,
    parse_action_context,
)
from common.notion_client import NotionClient

ORIGIN = {"origin_channel": "C_ORIGIN", "origin_ts": "1700000000.12345"}
# ボタン → (ハンドラ, 許可される状態, Notion を更新するメソッド, 更新後の状態)
SENDERS = {
    "approve_violation": (handle_approve_violation, "未対応", "update_status", "警告済み"),
    "rewarn_violation": (handle_rewarn_violation, "期限超過", "update_rewarn_info", "再警告済み"),
}
UPDATERS = {
    "dismiss_violation": (handle_dismiss_violation, "未対応", "update_status", "対応不要"),
    "close_violation": (handle_close_violation, "期限超過", "mark_closed", "対応終了"),
}
ALL = {**SENDERS, **UPDATERS}


def _context(action_id, value=None, template=None, blocks=None, thread_ts=None):
    return parse_action_context({
        "type": "block_actions",
        "container": {"channel_id": "C_ADMIN", "message_ts": "2.0", "thread_ts": thread_ts},
        "message": {"blocks": blocks or [{"type": "actions", "elements": []}]},
        "state": {"values": {"t": {"s": {"selected_option": {"value": template}}}}} if template else {},
        "actions": [{
            "action_id": action_id,
            "value": json.dumps(value or {**ORIGIN, "notion_page_id": "p1"}),
        }],
    })


@pytest.fixture
def notion():
    mock = MagicMock(spec=NotionClient)
    for name in ("update_status", "update_rewarn_info", "mark_closed", "set_template_relation"):
        getattr(mock, name).return_value = True
    return mock


@pytest.fixture
def slack():
    return MagicMock()


def _posts(slack, channel):
    return [
        c.kwargs for c in slack.chat_postMessage.call_args_list if c.kwargs["channel"] == channel
    ]


def _buttons(blocks):
    return [e for b in blocks if b["type"] == "actions" for e in b["elements"]]


@pytest.mark.parametrize("action_id", SENDERS)
def test_record_failure_then_retry_never_resends(action_id, notion, slack):
    handler, status, method, target = SENDERS[action_id]
    notion.get_status.return_value = status
    getattr(notion, method).return_value = False

    assert handler(_context(action_id), slack, notion, "U1", "admin") is False
    assert len(_posts(slack, "C_ORIGIN")) == 1
    shown = slack.chat_update.call_args.kwargs
    assert "送信済み" in shown["text"]
    (button,) = _buttons(shown["blocks"])
    assert button["action_id"] == "retry_record"
    assert len(button["value"]) <= 2000
    first_call = getattr(notion, method).call_args

    retry = _context("retry_record", json.loads(button["value"]), blocks=shown["blocks"])
    # 再試行も失敗したら、ボタンは残る
    assert handle_retry_record(retry, slack, notion, "U2") is False
    shown = slack.chat_update.call_args.kwargs
    assert len(_buttons(shown["blocks"])) == 1

    getattr(notion, method).return_value = True
    assert handle_retry_record(retry, slack, notion, "U2") is True
    # 送信日時と対応者は、最初に送ったときのもの
    assert getattr(notion, method).call_args == first_call
    assert len(_posts(slack, "C_ORIGIN")) == 1
    shown = slack.chat_update.call_args.kwargs
    assert shown["text"] == target
    assert _buttons(shown["blocks"]) == []
    # 前回の「記録に失敗」の表示は残らない
    assert len([b for b in shown["blocks"] if b["type"] == "context"]) == 1


def test_template_relation_failure_can_be_retried(notion, slack):
    notion.get_status.return_value = "未対応"
    notion.set_template_relation.return_value = False
    context = _context("approve_violation", template="tmpl-1")
    assert handle_approve_violation(context, slack, notion, "U1") is False
    (button,) = _buttons(slack.chat_update.call_args.kwargs["blocks"])

    notion.get_status.return_value = "警告済み"  # ステータスだけは更新できている
    notion.set_template_relation.return_value = True
    assert handle_retry_record(
        _context("retry_record", json.loads(button["value"])), slack, notion, "U1",
    ) is True
    notion.set_template_relation.assert_called_with("p1", "tmpl-1")


def test_retry_does_not_reopen_closed_record(notion, slack):
    notion.get_status.return_value = "対応終了"
    value = {"op": "rewarn_violation", "notion_page_id": "p1", "sent_at": "2026-01-01T00:00:00+00:00"}
    assert handle_retry_record(_context("retry_record", value), slack, notion, "U1") is True
    notion.update_rewarn_info.assert_not_called()


@pytest.mark.parametrize("value", [{}, {"op": "close_violation", "notion_page_id": "p1", "sent_at": "x"}])
def test_retry_with_invalid_value_does_nothing(value, notion, slack):
    context = _context("retry_record", value or {"x": 1})
    assert handle_retry_record(context, slack, notion, "U1") is False
    notion.get_status.assert_not_called()


@pytest.mark.parametrize("action_id", UPDATERS)
def test_update_only_failure_keeps_buttons(action_id, notion, slack):
    handler, status, method, _ = UPDATERS[action_id]
    notion.get_status.return_value = status
    getattr(notion, method).return_value = False
    assert handler(_context(action_id, thread_ts="1.0"), slack, notion, "U1") is False
    slack.chat_update.assert_not_called()
    (notice,) = _posts(slack, "C_ADMIN")
    assert notice["thread_ts"] == "1.0"  # 48h 通知はスレッド返信なので、親の ts に付ける


ALLOWED = {
    "approve_violation": {"未対応"},
    "dismiss_violation": {"未対応"},
    "rewarn_violation": {"警告済み", "期限超過"},
    "close_violation": {"警告済み", "期限超過", "再警告済み"},
}


@pytest.mark.parametrize("status", ["未対応", "警告済み", "期限超過", "再警告済み", "対応終了", "対応不要", ""])
@pytest.mark.parametrize("action_id", ALL)
def test_only_allowed_transitions_run(action_id, status, notion, slack):
    handler, _, method, _ = ALL[action_id]
    notion.get_status.return_value = status
    assert handler(_context(action_id), slack, notion, "U1") is True
    allowed = status in ALLOWED[action_id]
    assert getattr(notion, method).called is allowed
    assert bool(_posts(slack, "C_ORIGIN")) is (allowed and action_id in SENDERS)
    # 許可されない場合も、残っていたボタンは消える
    shown = slack.chat_update.call_args.kwargs
    assert _buttons(shown["blocks"]) == []
    assert ("処理済み" in shown["text"]) is not allowed


@pytest.mark.parametrize("action_id", ALL)
def test_unknown_status_or_missing_page_does_nothing(action_id, notion, slack):
    handler, _, method, _ = ALL[action_id]
    notion.get_status.return_value = None
    assert handler(_context(action_id), slack, notion, "U1") is False
    assert handler(_context(action_id, ORIGIN), slack, notion, "U1") is False
    getattr(notion, method).assert_not_called()
    assert _posts(slack, "C_ORIGIN") == []
    assert len(_posts(slack, "C_ADMIN")) == 2


def test_send_failure_records_nothing_and_tells_admin(notion, slack):
    notion.get_status.return_value = "未対応"
    slack.chat_postMessage.side_effect = [TimeoutError("x"), {"ok": True}]
    assert handle_approve_violation(_context("approve_violation"), slack, notion, "U1") is False
    notion.update_status.assert_not_called()
    slack.chat_update.assert_not_called()
    assert "失敗" in _posts(slack, "C_ADMIN")[0]["text"]


def test_chat_update_failure_after_record_does_not_resend(notion, slack):
    notion.get_status.side_effect = ["未対応", "警告済み"]
    slack.chat_update.side_effect = [RuntimeError("x"), {"ok": True}]
    context = _context("approve_violation")
    assert handle_approve_violation(context, slack, notion, "U1") is False
    assert "警告済み" in _posts(slack, "C_ADMIN")[0]["text"]
    assert handle_approve_violation(context, slack, notion, "U1") is True
    assert len(_posts(slack, "C_ORIGIN")) == 1


def test_record_and_chat_update_failure_offers_retry_in_thread(notion, slack):
    """記録も表示の更新も失敗したら、再試行ボタンはスレッドに出す。残ったボタンを押しても再送しない"""
    notion.get_status.return_value = "未対応"
    notion.update_status.return_value = False
    slack.chat_update.side_effect = RuntimeError("x")
    context = _context("approve_violation")
    assert handle_approve_violation(context, slack, notion, "U1") is False
    (button,) = _buttons(_posts(slack, "C_ADMIN")[0]["blocks"])
    assert button["action_id"] == "retry_record"

    notion.update_status.return_value = True
    handle_approve_violation(context, slack, notion, "U1")
    assert len(_posts(slack, "C_ORIGIN")) == 1
    assert notion.update_status.call_count == 2
    assert actions._sent_unrecorded == {}


@pytest.mark.parametrize("recorded, body, health", [(True, "OK", "正常"), (False, "Action Failed", "エラー")])
def test_handler_reports_record_failure(
    recorded, body, health, mock_external_services, mock_config, mocker,
    load_contract_fixture, to_apigw_form_event,
):
    mock_external_services["signature"].is_valid_request.return_value = True
    mock_external_services["notion"].update_status.return_value = recorded
    write_health = mocker.patch("app_alert.handler.write_health")
    payload = load_contract_fixture("interactivity_button_click_approve.json")
    assert lambda_handler(to_apigw_form_event(payload), {})["body"] == body
    assert write_health.call_args.args[1] == health


@pytest.mark.parametrize(
    "resp, expected",
    [
        (MagicMock(ok=True, json=lambda: {"properties": {"対応ステータス": {"select": {"name": "警告済み"}}}}), "警告済み"),
        (MagicMock(ok=True, json=lambda: {"properties": {"対応ステータス": {"select": None}}}), ""),
        (MagicMock(ok=False, status_code=500), None),
        (TimeoutError("x"), None),
    ],
)
def test_get_status(mocker, resp, expected):
    mocker.patch("common.notion_client.requests.get", side_effect=[resp])
    assert NotionClient("k", "db").get_status("p1") == expected
