"""A-11: Lambda D は 1 件・1 段の失敗で、残りのレコードと段を止めない"""
from unittest.mock import MagicMock

import pytest

from app_remind import handler as remind
from app_remind.services import reminder
from app_remind.services.reminder import (
    MessageState,
    check_message_exists,
    process_deletion_check,
    process_reminders,
    process_unnotified,
)
from common.notion_client import NotionClient


def _page(page_id):
    return {
        "id": page_id,
        "properties": {
            "投稿リンク": {"url": "https://ws.slack.com/archives/C1/p1700000500000200"},
            "投稿内容": {"title": [{"plain_text": "合成の投稿"}]},
        },
    }


@pytest.fixture
def notion():
    mock = MagicMock(spec=NotionClient)
    for name in ("extract_reminder_fields", "parse_slack_link", "parse_slack_thread_ts"):
        setattr(mock, name, getattr(NotionClient, name))
    pages = [_page("p1"), _page("p2")]
    mock.query_approved_unreminded.return_value = pages
    mock.query_active_violations.return_value = pages
    mock.query_unnotified.return_value = pages
    return mock


def test_timeout_is_unknown_not_deleted():
    """タイムアウトで確認できない投稿を、削除とみなさないこと"""
    slack = MagicMock()
    slack.conversations_history.side_effect = TimeoutError("timed out")
    assert check_message_exists(slack, "C1", "1.1") is MessageState.UNKNOWN


@pytest.mark.parametrize("process", [process_reminders, process_deletion_check])
def test_timeout_on_one_record_does_not_stop_the_rest(notion, process):
    """1 件目がタイムアウトしても、2 件目の削除を処理すること"""
    slack = MagicMock()
    slack.conversations_history.side_effect = [TimeoutError("timed out"), {"messages": []}]

    stats = process(notion=notion, slack_clients={"ws": slack})

    assert stats["errors"] == 1
    notion.mark_closed.assert_called_once_with("p2")


@pytest.mark.parametrize("process", [process_reminders, process_deletion_check, process_unnotified])
def test_unexpected_error_on_one_record_does_not_stop_the_rest(notion, mocker, process):
    """Slack 以外の想定外の例外でも、失敗を数えて残りを処理すること"""
    resolve = mocker.patch.object(
        reminder, "_resolve_slack_client", side_effect=[RuntimeError("boom"), None],
    )

    stats = process(notion=notion, slack_clients={})

    assert resolve.call_count == 2
    assert (stats["errors"], stats["skipped_no_client"]) == (1, 1)


@pytest.mark.parametrize("failed", ["process_reminders", "process_deletion_check", "process_unnotified"])
def test_failed_stage_does_not_stop_other_stages(mocker, failed):
    """Notion の検索の失敗などで段ごと失敗しても、ほかの段を実行し、ヘルスはエラーにすること"""
    mocker.patch.object(remind, "load_config")
    mocker.patch.object(remind, "NotionClient")
    write_health = mocker.patch.object(remind, "write_health")
    stages = {
        name: mocker.patch.object(remind, name, return_value={"errors": 0})
        for name in ("process_reminders", "process_deletion_check", "process_unnotified")
    }
    stages[failed].side_effect = RuntimeError("Notion query error")

    assert remind.lambda_handler({}, None) == {"statusCode": 200, "body": "ok"}

    for stage in stages.values():
        stage.assert_called_once()
    status, summary = write_health.call_args.args[1:]
    assert status == "エラー"
    assert summary.endswith("の失敗: 1件")
