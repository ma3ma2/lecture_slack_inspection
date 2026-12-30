"""元投稿の存在確認 (exists / deleted / unknown) とスレッド返信の扱いのテスト (ISS-04・05)"""
from unittest.mock import MagicMock

import pytest
from slack_sdk.errors import SlackApiError

from app_remind.services.reminder import (
    MessageState,
    check_message_exists,
    process_deletion_check,
    process_reminders,
)
from common.notion_client import NotionClient

PARENT_TS = "1700000000.000100"
REPLY_TS = "1700000500.000200"
PARENT_LINK = "https://ws.slack.com/archives/C1/p1700000000000100"
REPLY_LINK = f"https://ws.slack.com/archives/C1/p1700000500000200?thread_ts={PARENT_TS}&cid=C1"
PARENT = {"ts": PARENT_TS}


@pytest.mark.parametrize(
    "url, expected",
    [
        (REPLY_LINK, PARENT_TS),
        (f"https://ws.slack.com/archives/C1/p1700000500000200?cid=C1&thread_ts={PARENT_TS}", PARENT_TS),
        (PARENT_LINK, None),
        (None, None),
        ("", None),
    ],
)
def test_parse_slack_thread_ts(url, expected):
    assert NotionClient.parse_slack_thread_ts(url) == expected


def test_tombstone_is_deleted():
    slack = MagicMock()
    slack.conversations_history.return_value = {
        "messages": [{"ts": PARENT_TS, "subtype": "tombstone"}]
    }
    assert check_message_exists(slack, "C1", PARENT_TS) is MessageState.DELETED


@pytest.mark.parametrize("thread_ts", [None, PARENT_TS])
def test_non_reply_uses_history(thread_ts):
    slack = MagicMock()
    slack.conversations_history.return_value = {"messages": [PARENT]}
    assert check_message_exists(slack, "C1", PARENT_TS, thread_ts) is MessageState.EXISTS
    slack.conversations_replies.assert_not_called()


@pytest.mark.parametrize(
    "response, expected",
    [
        ({"messages": [PARENT, {"ts": REPLY_TS}]}, MessageState.EXISTS),
        # 親が削除されていても、返信が残っていれば存在する
        ({"messages": [{"ts": PARENT_TS, "subtype": "tombstone"}, {"ts": REPLY_TS}]}, MessageState.EXISTS),
        ({"messages": [PARENT]}, MessageState.DELETED),
        ({"messages": [PARENT, {"ts": REPLY_TS, "subtype": "tombstone"}]}, MessageState.DELETED),
        ({"messages": [PARENT], "has_more": True}, MessageState.UNKNOWN),
    ],
)
def test_reply_is_checked_with_replies(response, expected):
    slack = MagicMock()
    slack.conversations_replies.return_value = response
    assert check_message_exists(slack, "C1", REPLY_TS, PARENT_TS) is expected
    slack.conversations_history.assert_not_called()
    kwargs = slack.conversations_replies.call_args.kwargs
    assert (kwargs["channel"], kwargs["ts"]) == ("C1", PARENT_TS)
    assert kwargs["limit"] > 1  # 親が先頭に入るので 1 では返信が落ちる


def test_reply_api_error_is_unknown():
    slack = MagicMock()
    slack.conversations_replies.side_effect = SlackApiError("x", {"ok": False, "error": "ratelimited"})
    assert check_message_exists(slack, "C1", REPLY_TS, PARENT_TS) is MessageState.UNKNOWN


def _run(process, slack):
    page = {
        "id": "page-1",
        "properties": {
            "投稿リンク": {"url": REPLY_LINK},
            "投稿内容": {"title": [{"plain_text": "合成の投稿"}]},
            "通知チャンネルID": {"rich_text": [{"plain_text": "C_ADMIN"}]},
            "通知メッセージTS": {"rich_text": [{"plain_text": "1700009999.000100"}]},
        },
    }
    notion = MagicMock(spec=NotionClient)
    for name in ("extract_reminder_fields", "parse_slack_link", "parse_slack_thread_ts"):
        setattr(notion, name, getattr(NotionClient, name))
    notion.query_approved_unreminded.return_value = [page]
    notion.query_active_violations.return_value = [page]
    return process(notion=notion, slack_clients={"ws": slack}), notion


@pytest.mark.parametrize("process", [process_reminders, process_deletion_check])
def test_existing_reply_is_not_closed(process):
    slack = MagicMock()
    slack.conversations_history.return_value = {"messages": []}  # 返信は history に出ない
    slack.conversations_replies.return_value = {"messages": [PARENT, {"ts": REPLY_TS}]}
    stats, notion = _run(process, slack)
    notion.mark_closed.assert_not_called()
    slack.chat_postMessage.assert_not_called()
    assert stats["errors"] == 0


@pytest.mark.parametrize("process", [process_reminders, process_deletion_check])
def test_deleted_reply_is_closed(process):
    slack = MagicMock()
    slack.conversations_replies.return_value = {"messages": [PARENT]}
    _, notion = _run(process, slack)
    notion.mark_closed.assert_called_once_with("page-1")
    slack.chat_postMessage.assert_called_once()
