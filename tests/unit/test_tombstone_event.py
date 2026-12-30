"""返信の付いた投稿の削除 (tombstone) を編集として扱わず、Lambda D に任せる (O-8 M-1)"""
import json
from unittest.mock import MagicMock

import pytest

from app_inspect.components.slack_event_parser import parse_slack_message_event
from app_inspect.handler import lambda_handler
from app_inspect.services.models import ModerationResult
from app_inspect.services.violation_transition import decide_edit_transition
from app_remind.services.reminder import process_deletion_check, process_reminders
from common.notion_client import NotionClient

TS = "1700000000.000100"
TOMBSTONE = {
    "type": "message", "subtype": "tombstone", "user": "USLACKBOT", "hidden": True,
    "text": "This message was deleted.", "ts": TS, "thread_ts": TS, "reply_count": 1,
}


def _changed_event(message):
    return {
        "type": "event_callback",
        "team_id": "T1",
        "event": {
            "type": "message", "subtype": "message_changed", "channel": "C1", "hidden": True,
            "message": message,
            "previous_message": {"type": "message", "user": "U1", "text": "合成の投稿", "ts": TS, "thread_ts": TS},
        },
    }


def test_parser_ignores_tombstone_but_keeps_edits():
    assert parse_slack_message_event(_changed_event(TOMBSTONE)) is None
    edited = {"type": "message", "user": "U1", "text": "編集後", "ts": TS, "thread_ts": TS}
    assert parse_slack_message_event(_changed_event(edited)).kind == "edited_message"


def test_handler_does_not_judge_or_close_on_tombstone(mock_external_services, mock_config, mocker):
    mock_external_services["signature"].is_valid_request.return_value = True
    run_moderation = mocker.patch("app_inspect.handler.run_moderation")
    resp = lambda_handler({"headers": {}, "body": json.dumps(_changed_event(TOMBSTONE))}, {})
    assert resp == {"statusCode": 200, "body": "ignored"}
    run_moderation.assert_not_called()
    mock_external_services["notion"].mark_closed_by_edit.assert_not_called()
    mock_external_services["slack"].chat_postMessage.assert_not_called()


@pytest.mark.parametrize(
    "process, status",
    [(process_reminders, "警告済み"), (process_deletion_check, "期限超過"), (process_deletion_check, "再警告済み")],
)
def test_lambda_d_closes_tombstone_as_deleted(process, status):
    page = {
        "id": "p1",
        "properties": {
            "対応ステータス": {"select": {"name": status}},
            "投稿リンク": {"url": "https://ws.slack.com/archives/C1/p1700000000000100"},
            "通知チャンネルID": {"rich_text": [{"plain_text": "C_ADMIN"}]},
            "通知メッセージTS": {"rich_text": [{"plain_text": "2.0"}]},
        },
    }
    notion, slack = MagicMock(spec=NotionClient), MagicMock()
    for name in ("extract_reminder_fields", "parse_slack_link", "parse_slack_thread_ts"):
        setattr(notion, name, getattr(NotionClient, name))
    notion.query_approved_unreminded.return_value = [page]
    notion.query_active_violations.return_value = [page]
    notion.mark_closed.return_value = True
    slack.conversations_history.return_value = {"messages": [TOMBSTONE]}

    process(notion=notion, slack_clients={"ws": slack})

    notion.mark_closed.assert_called_once_with("p1")
    assert "投稿が削除されました" in slack.chat_postMessage.call_args.kwargs["text"]


def test_unhandled_record_stays_open(mocker):
    """未対応 は、違反でない編集でも閉じず、削除の確認の対象にもしない (#32 で決めた扱い)"""
    page = {"id": "p1", "properties": {"対応ステータス": {"select": {"name": "未対応"}}}}
    safe = ModerationResult(False, "low", [], "", "")
    decision = decide_edit_transition(existing_page=page, result=safe, min_severity_to_alert="low")
    assert decision.action == "no_action"

    query = mocker.patch.object(NotionClient, "_query", return_value=[])
    NotionClient("k", "db").query_active_violations()
    assert "未対応" not in json.dumps(query.call_args.args[0], ensure_ascii=False)
