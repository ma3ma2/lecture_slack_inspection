"""対応終了への更新に失敗したとき、「対応終了にした」と通知しない (ISS-12)"""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app_inspect.services.inspection_flow import handle_edited_message
from app_inspect.services.models import InspectEvent, ModerationResult
from app_remind.services.reminder import process_deletion_check, process_reminders
from common.notion_client import NotionClient
from common.observability import build_context

PAGE = {
    "id": "p1",
    "properties": {
        "対応ステータス": {"select": {"name": "警告済み"}},
        "投稿リンク": {"url": "https://ws.slack.com/archives/C1/p1700000000000100"},
        "通知チャンネルID": {"rich_text": [{"plain_text": "C_ADMIN"}]},
        "通知メッセージTS": {"rich_text": [{"plain_text": "2.0"}]},
    },
}


@pytest.fixture
def notion():
    mock = MagicMock(spec=NotionClient)
    for name in ("extract_reminder_fields", "parse_slack_link", "parse_slack_thread_ts"):
        setattr(mock, name, getattr(NotionClient, name))
    mock.query_approved_unreminded.return_value = [PAGE]
    mock.query_active_violations.return_value = [PAGE]
    mock.find_violation_by_message_ts.return_value = PAGE
    return mock


@pytest.mark.parametrize(
    "process, key", [(process_reminders, "already_deleted"), (process_deletion_check, "deleted")],
)
def test_deleted_post_is_not_announced_when_close_fails(process, key, notion):
    slack = MagicMock()
    slack.conversations_history.return_value = {"messages": []}

    notion.mark_closed.return_value = False
    stats = process(notion=notion, slack_clients={"ws": slack})
    assert (stats["errors"], stats[key]) == (1, 0)
    slack.chat_postMessage.assert_not_called()

    notion.mark_closed.return_value = True
    stats = process(notion=notion, slack_clients={"ws": slack})
    assert (stats["errors"], stats[key]) == (0, 1)
    slack.chat_postMessage.assert_called_once()


@pytest.mark.parametrize("closed, body", [(True, "ok"), (False, "error_handled")])
def test_edit_close_result_is_announced_as_is(closed, body, notion):
    slack = MagicMock()
    notion.mark_closed_by_edit.return_value = closed
    resp = handle_edited_message(
        context=build_context({}, None, "app_inspect"),
        cfg=SimpleNamespace(min_severity_to_alert="low"),
        inspect_event=InspectEvent("edited_message", "T1", "C1", "U1", "1700000000.000100", "合成の投稿"),
        slack_client=slack,
        notion=notion,
        moderate_text=lambda _: ModerationResult(False, "low", [], "", ""),
    )
    assert resp["body"] == body
    text = slack.chat_postMessage.call_args.kwargs["text"]
    assert ("対応終了にしました" in text) is closed
    assert ("手動で更新" in text) is not closed
