"""記録と通知の片方だけが成功したときの扱いと、未通知の違反の回収 (O-8 M-4・A-3)"""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import jsonschema
import pytest
from slack_sdk.errors import SlackApiError

from app_inspect.components.slack_event_parser import parse_slack_message_event
from app_inspect.services.inspection_flow import handle_new_message
from app_inspect.services.models import InspectEvent, ModerationResult
from app_remind import handler as remind_handler
from app_remind.services.reminder import MAX_RECOVERIES_PER_RUN, process_unnotified
from common.notion_client import NotionClient
from common.observability import build_context

TS = "1700000500.000200"
PARENT_TS = "1700000000.000100"
CONTEXT = build_context({}, None, "app_inspect")


# --- Lambda A ---

def _inspect(slack, notion, thread_ts=None):
    return handle_new_message(
        context=CONTEXT,
        cfg=SimpleNamespace(
            min_severity_to_alert="low", alert_private_channel_id="C_ALERT", use_mock_openai=False,
            notion_api_key="k", notion_template_db_id="",
        ),
        inspect_event=InspectEvent("new_message", "T1", "C1", "U1", TS, "合成の投稿", thread_ts=thread_ts),
        slack_client=slack,
        notion=notion,
        moderate_text=lambda _: ModerationResult(True, "high", ["c"], "r", ""),
    )


@pytest.fixture
def a_env():
    slack, notion = MagicMock(), MagicMock(spec=NotionClient)
    slack.chat_getPermalink.return_value = {"permalink": "https://ws.slack.com/archives/C1/p1"}
    slack.chat_postMessage.return_value = {"ok": True, "ts": "2.0"}
    notion.check_duplicate_violation.return_value = False
    notion.create_violation_log.return_value = "p1"
    notion.update_admin_notification.return_value = True
    return slack, notion


@pytest.mark.parametrize("thread_ts, expected_thread", [(None, None), (TS, None), (PARENT_TS, PARENT_TS)])
def test_permalink_failure_does_not_stop_record_and_alert(a_env, thread_ts, expected_thread):
    slack, notion = a_env
    slack.chat_getPermalink.side_effect = SlackApiError("x", {"error": "ratelimited"})
    assert _inspect(slack, notion, thread_ts)["body"] == "ok"
    slack.chat_postMessage.assert_called_once()
    # 組み立てたリンクから、定期処理が投稿の場所を読める（返信を削除と誤判定しない）
    link = notion.create_violation_log.call_args.kwargs["post_link"]
    assert NotionClient.parse_slack_link(link)[:2] == ("C1", TS)
    assert NotionClient.parse_slack_thread_ts(link) == expected_thread


@pytest.mark.parametrize(
    "results, calls, body", [([True], 1, "ok"), ([False, True], 2, "ok"), ([False, False], 2, "error_handled")],
)
def test_saving_destination_is_retried_once(a_env, results, calls, body):
    slack, notion = a_env
    notion.update_admin_notification.side_effect = results
    assert _inspect(slack, notion)["body"] == body
    assert notion.update_admin_notification.call_count == calls
    slack.chat_postMessage.assert_called_once()


@pytest.mark.parametrize("edited", [False, True])
def test_parser_keeps_thread_ts(edited):
    message = {"user": "U1", "text": "合成", "ts": TS, "thread_ts": PARENT_TS}
    event = {"type": "message", "channel": "C1"}
    event.update({"subtype": "message_changed", "message": message} if edited else message)
    parsed = parse_slack_message_event({"type": "event_callback", "team_id": "T1", "event": event})
    assert parsed.thread_ts == PARENT_TS


# --- Lambda D ---

def _page(page_id="p1", admin_ts=""):
    def text(value):
        return {"rich_text": [{"plain_text": value}] if value else []}

    return {
        "id": page_id,
        "properties": {
            "対応ステータス": {"select": {"name": "未対応"}},
            "投稿リンク": {"url": "https://ws.slack.com/archives/C1/p1700000500000200"},
            "投稿内容": {"title": [{"plain_text": "合成の投稿"}]},
            "投稿者": text("@tester"),
            "team_id": text("T1"),
            "違反理由": text("合成の理由"),
            "違反カテゴリ": {"multi_select": [{"name": "勧誘"}]},
            "検出方法": {"select": {"name": "LLM"}},
            "信頼度": {"number": 0.9},
            "対象条文": {"relation": [{"id": "a1"}]},
            "通知メッセージTS": text(admin_ts),
        },
    }


@pytest.fixture
def d_env(mocker):
    slack, notion = MagicMock(), MagicMock(spec=NotionClient)
    slack.conversations_history.return_value = {"messages": [{"ts": TS}]}
    slack.chat_postMessage.return_value = {"ok": True, "ts": "2.0"}
    for name in (
        "extract_reminder_fields", "extract_alert_fields", "parse_slack_link", "parse_slack_thread_ts",
    ):
        setattr(notion, name, getattr(NotionClient, name))
    notion.query_unnotified.return_value = [_page()]
    notion.get_article_name.return_value = "第1条"
    params = {"bot_token": "xoxb", "alert_channel_id": "C_ALERT"}
    mocker.patch(
        "app_remind.services.reminder.get_parameter_by_name",
        side_effect=lambda name: params.get(name.rsplit("/", 1)[1], ""),
    )
    mocker.patch("app_remind.services.reminder.WebClient", return_value=slack)
    return SimpleNamespace(slack=slack, notion=notion, params=params)


def test_unnotified_violation_is_resent_with_working_buttons(d_env, alert_button_value_schema):
    stats = process_unnotified(d_env.notion)
    assert (stats["resent"], stats["errors"]) == (1, 0)
    kwargs = d_env.slack.chat_postMessage.call_args.kwargs
    assert kwargs["channel"] == "C_ALERT"
    buttons = {e["action_id"]: json.loads(e["value"]) for e in kwargs["blocks"][-1]["elements"]}
    assert set(buttons) == {"approve_violation", "dismiss_violation"}
    for value in buttons.values():
        jsonschema.validate(value, alert_button_value_schema)
        assert (value["notion_page_id"], value["origin_channel"], value["origin_ts"]) == ("p1", "C1", TS)
        assert value["article_id"] == "第1条"
    d_env.notion.update_admin_notification.assert_called_once_with("p1", "C_ALERT", "2.0")


@pytest.mark.parametrize(
    "current, deleted, errors", [(_page(), True, 1), (_page(admin_ts="2.0"), False, 0), (None, False, 1)],
)
def test_unsaved_destination_does_not_pile_up_alerts(d_env, current, deleted, errors):
    d_env.notion.update_admin_notification.return_value = False
    d_env.notion.get_page.return_value = current
    assert process_unnotified(d_env.notion)["errors"] == errors
    assert d_env.slack.chat_delete.called is deleted


def test_send_failure_is_counted_and_others_continue(d_env):
    d_env.notion.query_unnotified.return_value = [_page("p1"), _page("p2")]
    d_env.slack.chat_postMessage.side_effect = [TimeoutError("x"), {"ok": True, "ts": "2.0"}]
    stats = process_unnotified(d_env.notion)
    assert (stats["resent"], stats["errors"]) == (1, 1)
    d_env.notion.update_admin_notification.assert_called_once_with("p2", "C_ALERT", "2.0")


def test_not_sent_when_deleted_unknown_or_no_channel(d_env):
    history = d_env.slack.conversations_history
    history.return_value = {"messages": []}
    assert process_unnotified(d_env.notion)["skipped_deleted"] == 1
    history.side_effect = SlackApiError("x", {"error": "ratelimited"})
    assert process_unnotified(d_env.notion)["errors"] == 1
    history.side_effect, history.return_value = None, {"messages": [{"ts": TS}]}
    d_env.params["alert_channel_id"] = ""
    assert process_unnotified(d_env.notion)["errors"] == 1
    d_env.slack.chat_postMessage.assert_not_called()


def test_number_of_recoveries_per_run_is_limited(d_env):
    d_env.notion.query_unnotified.return_value = [_page(f"p{i}") for i in range(MAX_RECOVERIES_PER_RUN + 5)]
    assert process_unnotified(d_env.notion)["resent"] == MAX_RECOVERIES_PER_RUN


def test_query_unnotified_excludes_batch_recent_and_old(mocker):
    post = mocker.patch("common.notion_client.requests.post")
    post.return_value.json.return_value = {"results": []}
    NotionClient("k", "db").query_unnotified(3, 24)
    conditions = post.call_args.kwargs["json"]["filter"]["and"]
    assert {"property": "検出方法", "select": {"does_not_equal": "バッチLLM"}} in conditions
    assert {"property": "通知メッセージTS", "rich_text": {"is_empty": True}} in conditions
    created = {k: v for c in conditions if "timestamp" in c for k, v in c["created_time"].items()}
    assert created["on_or_after"] < created["on_or_before"]


def test_recovery_failure_does_not_fail_the_whole_run(mocker):
    mocker.patch.object(remind_handler, "load_config")
    mocker.patch.object(remind_handler, "NotionClient")
    mocker.patch.object(remind_handler, "write_health")
    mocker.patch.object(remind_handler, "process_reminders", return_value={"errors": 0})
    mocker.patch.object(remind_handler, "process_deletion_check", return_value={"errors": 0})
    mocker.patch.object(remind_handler, "process_unnotified", side_effect=RuntimeError("x"))
    assert remind_handler.lambda_handler({}, None)["body"] == "ok"
