"""48h 経過通知の順序と再試行: 送れたときだけ 期限超過 にする (O-8 M-3)"""
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest
from slack_sdk.errors import SlackApiError

from app_remind.services.reminder import process_reminders
from common.notion_client import NotionClient

SENT_TS = "3.0"


def _page(*, has_thread=True, team_id="T1", status="警告済み"):
    def text(value):
        return {"rich_text": [{"plain_text": value}] if value else []}

    return {
        "id": "p1",
        "properties": {
            "対応ステータス": {"select": {"name": status}},
            "投稿リンク": {"url": "https://ws.slack.com/archives/C1/p1700000000000100"},
            "警告送信日時": {"date": {"start": (datetime.now(timezone.utc) - timedelta(hours=50)).isoformat()}},
            "投稿内容": {"title": [{"plain_text": "合成の投稿"}]},
            "team_id": text(team_id),
            "通知チャンネルID": text("C_ADMIN" if has_thread else ""),
            "通知メッセージTS": text("2.0" if has_thread else ""),
        },
    }


@pytest.fixture
def env(mocker):
    calls = MagicMock()
    slack, notion = calls.slack, calls.notion
    slack.conversations_history.return_value = {"messages": [{"ts": "1700000000.000100"}]}
    slack.chat_postMessage.return_value = {"ok": True, "ts": SENT_TS}
    for name in ("extract_reminder_fields", "is_past_threshold", "parse_slack_link", "parse_slack_thread_ts"):
        setattr(notion, name, getattr(NotionClient, name))
    calls.params = {"bot_token": "xoxb", "alert_channel_id": "C_ALERT"}
    mocker.patch(
        "app_remind.services.reminder.get_parameter_by_name",
        side_effect=lambda name: calls.params.get(name.rsplit("/", 1)[1], ""),
    )
    mocker.patch("app_remind.services.reminder.WebClient", return_value=slack)

    def run(page):
        notion.query_approved_unreminded.return_value = [page]
        return process_reminders(notion=notion, slack_clients={"ws": slack})

    calls.run = run
    return calls


def test_notifies_before_marking(env):
    stats = env.run(_page())
    names = [c[0] for c in env.mock_calls]
    assert names.index("slack.chat_postMessage") < names.index("notion.mark_48h_over")
    assert env.slack.chat_postMessage.call_args.kwargs["thread_ts"] == "2.0"
    assert (stats["expired"], stats["notified_48h"], stats["errors"]) == (1, 1, 0)


@pytest.mark.parametrize("error", [SlackApiError("x", {"error": "ratelimited"}), TimeoutError("x")])
def test_send_failure_keeps_status_for_next_run(env, error):
    env.slack.chat_postMessage.side_effect = error
    stats = env.run(_page())
    env.notion.mark_48h_over.assert_not_called()
    assert (stats["expired"], stats["notified_48h"], stats["errors"]) == (0, 0, 1)


@pytest.mark.parametrize(
    "current, deleted, errors",
    [
        (_page(), True, 1),  # 更新できていない → 次回に送り直すので、今の通知は消す
        (_page(status="期限超過"), False, 0),  # 応答だけ失われ、更新はできていた
        (None, False, 1),  # 確かめられない → 通知は残す
    ],
)
def test_mark_failure_does_not_pile_up_notifications(env, current, deleted, errors):
    env.notion.mark_48h_over.return_value = False
    env.notion.get_page.return_value = current
    stats = env.run(_page())
    assert env.slack.chat_delete.called is deleted
    if deleted:
        env.slack.chat_delete.assert_called_once_with(channel="C_ADMIN", ts=SENT_TS)
    assert stats["errors"] == errors
    assert stats["expired"] == 1 - errors


def test_delete_failure_does_not_stop_processing(env):
    env.notion.mark_48h_over.return_value = False
    env.notion.get_page.return_value = _page()
    env.slack.chat_delete.side_effect = SlackApiError("x", {"error": "cant_delete_message"})
    assert env.run(_page())["errors"] == 1


def test_no_thread_falls_back_to_alert_channel(env):
    stats = env.run(_page(has_thread=False))
    kwargs = env.slack.chat_postMessage.call_args.kwargs
    assert kwargs["channel"] == "C_ALERT"
    assert "thread_ts" not in kwargs
    env.notion.update_admin_notification.assert_called_once_with("p1", "C_ALERT", SENT_TS)
    assert (stats["notified_48h"], stats["errors"]) == (1, 0)


def test_unavailable_alert_channel_is_retried_next_run(env):
    env.params["alert_channel_id"] = ""
    stats = env.run(_page(has_thread=False))
    env.slack.chat_postMessage.assert_not_called()
    env.notion.mark_48h_over.assert_not_called()
    assert stats["errors"] == 1


def test_no_destination_at_all_is_expired_and_counted(env):
    stats = env.run(_page(has_thread=False, team_id=""))
    env.slack.chat_postMessage.assert_not_called()
    env.notion.mark_48h_over.assert_called_once_with("p1")
    assert (stats["expired"], stats["expired_unnotified"], stats["notified_48h"]) == (1, 1, 0)
