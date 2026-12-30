"""終了済みの投稿が編集で再び違反になったら、未対応 に戻して新しいアラートを出す (O-8 L-2 / ISS-17)"""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app_inspect.services.inspection_flow import handle_edited_message
from app_inspect.services.models import InspectEvent, ModerationResult
from common.notion_client import NotionClient
from common.observability import build_context

VIOLATION = ModerationResult(True, "high", ["c"], "r", "", confidence=0.8, method="LLM")
SAFE = ModerationResult(False, "low", [], "", "")


def _page(status):
    return {
        "id": "p1",
        "properties": {
            "対応ステータス": {"select": {"name": status}},
            "投稿リンク": {"url": "https://ws.slack.com/archives/C1/p1700000000000100"},
            "通知チャンネルID": {"rich_text": [{"plain_text": "C_OLD"}]},
            "通知メッセージTS": {"rich_text": [{"plain_text": "1.0"}]},
        },
    }


@pytest.fixture
def env():
    slack, notion = MagicMock(), MagicMock(spec=NotionClient)
    slack.chat_getPermalink.return_value = {"permalink": "https://ws.slack.com/archives/C1/p1"}
    slack.chat_postMessage.return_value = {"ok": True, "ts": "2.0"}
    notion.extract_reminder_fields = NotionClient.extract_reminder_fields
    notion.check_duplicate_violation.return_value = True  # 同じ投稿の記録は既にある
    notion.reopen_violation.return_value = True
    notion.update_admin_notification.return_value = True
    return slack, notion


def _edit(env, status, result=VIOLATION, min_severity="low"):
    slack, notion = env
    notion.find_violation_by_message_ts.return_value = _page(status)
    failures = []
    resp = handle_edited_message(
        context=build_context({}, None, "app_inspect"),
        cfg=SimpleNamespace(
            min_severity_to_alert=min_severity, alert_private_channel_id="C_ALERT", use_mock_openai=False,
            notion_api_key="k", notion_template_db_id="",
        ),
        inspect_event=InspectEvent("edited_message", "T1", "C1", "U1", "1700000000.000100", "合成の投稿"),
        slack_client=slack, notion=notion, moderate_text=lambda _: result, failures=failures,
    )
    return resp["body"], failures


@pytest.mark.parametrize("status", ["対応終了", "対応不要"])
def test_terminal_record_is_reopened_with_new_alert(status, env):
    slack, notion = env
    assert _edit(env, status) == ("ok", [])
    assert notion.reopen_violation.call_args.args == ("p1",)
    assert notion.reopen_violation.call_args.kwargs["post_content"] == "合成の投稿"
    notion.create_violation_log.assert_not_called()

    slack.chat_postMessage.assert_called_once()
    alert = slack.chat_postMessage.call_args.kwargs
    assert (alert["channel"], "thread_ts" in alert) == ("C_ALERT", False)
    assert status in alert["blocks"][0]["elements"][0]["text"]
    buttons = [e["action_id"] for b in alert["blocks"] if b["type"] == "actions" for e in b["elements"]]
    assert buttons == ["approve_violation", "dismiss_violation"]
    # 以後の返信や 48h 通知は、新しいアラートのスレッドに付く
    notion.update_admin_notification.assert_called_once_with(
        "p1", admin_channel_id="C_ALERT", admin_message_ts="2.0",
    )


@pytest.mark.parametrize("status", ["未対応", "警告済み", "期限超過", "再警告済み"])
def test_open_record_only_gets_thread_reply(status, env):
    slack, notion = env
    assert _edit(env, status) == ("ok", [])
    notion.reopen_violation.assert_not_called()
    assert slack.chat_postMessage.call_args.kwargs["thread_ts"] == "1.0"


@pytest.mark.parametrize("result, min_severity", [(SAFE, "low"), (
    ModerationResult(True, "low", [], "", ""), "high",
)])
def test_terminal_record_stays_closed_without_alertable_violation(result, min_severity, env):
    slack, notion = env
    assert _edit(env, "対応終了", result, min_severity) == ("ok", [])
    notion.reopen_violation.assert_not_called()
    slack.chat_postMessage.assert_not_called()


def test_reopen_failure_is_told_in_old_thread_without_buttons(env):
    slack, notion = env
    notion.reopen_violation.return_value = False
    body, failures = _edit(env, "対応不要")
    assert (body, len(failures)) == ("error_handled", 1)
    slack.chat_postMessage.assert_called_once()
    reply = slack.chat_postMessage.call_args.kwargs
    assert (reply["channel"], reply["thread_ts"], "blocks" in reply) == ("C_OLD", "1.0", False)
    assert "手動で" in reply["text"]


def test_alert_failure_after_reopen_is_reported(env):
    slack, notion = env
    slack.chat_postMessage.side_effect = RuntimeError("x")
    body, failures = _edit(env, "対応終了")
    assert (body, len(failures)) == ("error_handled", 1)
    notion.update_admin_notification.assert_not_called()


def test_reopen_clears_destination_so_that_recovery_can_find_it(mocker):
    patch = mocker.patch("common.notion_client.requests.patch")
    patch.return_value.ok = True
    assert NotionClient("k", "db").reopen_violation("p1", "合成", "LLM") is True
    props = patch.call_args.kwargs["json"]["properties"]
    assert props["対応ステータス"] == {"select": {"name": "未対応"}}
    assert props["通知チャンネルID"] == props["通知メッセージTS"] == {"rich_text": []}
    assert props["検出日時"]["date"]["start"]
    assert "警告送信日時" not in props  # 前回の対応の記録は残す


def test_query_unnotified_finds_reopened_old_record_once(mocker):
    """作成が古い再オープンの記録は検出日時で探し、作成が新しい記録とは条件が重ならない"""
    query = mocker.patch.object(NotionClient, "_query", side_effect=[[{"id": "old"}], [{"id": "new"}]])
    assert [p["id"] for p in NotionClient("k", "db").query_unnotified(3, 24)] == ["new", "old"]
    reopened, created = [c.args[0]["and"] for c in query.call_args_list]

    def dates(conditions, key):
        return {k: v for c in conditions for k, v in c.get(key, {}).items()}

    boundary = dates(created, "created_time")["on_or_after"]
    assert dates(reopened, "created_time") == {"before": boundary}
    assert set(dates(reopened, "date")) == {"on_or_before", "on_or_after"}
    # 再オープンの直後は、Lambda A が通知を送る前かもしれないので待つ
    assert dates(created, "date") == {"on_or_before": dates(created, "created_time")["on_or_before"]}
