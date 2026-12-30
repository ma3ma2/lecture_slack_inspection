"""L-1: 投稿本文・判定理由の抜粋をログに出さない（D3）"""
import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import app_batch.handler as batch
import app_inspect.handler as inspect_app
from app_inspect.services.models import ModerationResult
from app_remind.services.reminder import process_deletion_check, process_reminders
from common.notion_client import NotionClient
from common.observability import build_context

POST = "合成の投稿です"
REASON = "合成の判定理由"


def test_app_inspect_logs_only_length(mocker, capsys):
    mocker.patch.object(inspect_app, "OpenAI")
    mocker.patch.object(
        inspect_app, "run_moderation", return_value=ModerationResult(False, "low", [], REASON, ""),
    )
    cfg = SimpleNamespace(use_mock_openai=False, openai_model="m", openai_api_key="k", llm_provider="openai")
    notion = MagicMock()
    notion.query_workspace_page_id.return_value = None

    inspect_app._build_moderation_executor(build_context({}, None, "app_inspect"), cfg, notion, "T1")(POST)

    out = capsys.readouterr().out
    assert f'"text_length":{len(POST)}' in out
    assert POST[:5] not in out
    assert REASON[:5] not in out


def test_app_batch_dry_run_logs_no_text(mocker, capsys):
    mocker.patch.object(batch, "load_config", return_value=MagicMock(
        use_mock_openai=True, max_messages_per_invoke=10, sleep_ms=0,
    ))
    mocker.patch.object(batch, "WebClient")
    mocker.patch.object(batch, "iter_channel_messages", return_value=iter([{"ts": "1.0", "text": POST}]))
    mocker.patch.object(batch, "_moderate", return_value=ModerationResult(True, "high", [], REASON, ""))

    batch.lambda_handler({"team_id": "T1", "channel_id": "C1", "dry_run": True}, None)

    out = capsys.readouterr().out
    (entry,) = [json.loads(x) for x in out.splitlines() if "dry_run_violation" in x]
    assert (entry["ts"], entry["text_length"], entry["has_rationale"]) == ("1.0", len(POST), True)
    assert POST[:5] not in out
    assert REASON[:5] not in out


def test_app_remind_logs_page_id_instead_of_text(caplog):
    def page(page_id, link):
        return {"id": page_id, "properties": {
            "投稿リンク": {"url": link}, "投稿内容": {"title": [{"plain_text": POST}]},
        }}

    notion = MagicMock(spec=NotionClient)
    for name in ("extract_reminder_fields", "parse_slack_link", "parse_slack_thread_ts"):
        setattr(notion, name, getattr(NotionClient, name))
    pages = [page("p1", None), page("p2", "https://ws.slack.com/archives/C1/p1700000500000200")]
    notion.query_approved_unreminded.return_value = pages
    notion.query_active_violations.return_value = pages
    slack = MagicMock()
    slack.conversations_history.return_value = {"messages": []}

    with caplog.at_level(logging.INFO):
        process_reminders(notion=notion, slack_clients={"ws": slack})
        process_deletion_check(notion=notion, slack_clients={"ws": slack})

    assert "p1" in caplog.text and "p2" in caplog.text
    assert POST[:5] not in caplog.text
