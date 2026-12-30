"""A-10: 一括判定の失敗の扱い・続きの位置・判定の構成"""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import app_batch.handler as batch
from app_batch.services.scanner import iter_channel_messages
from app_inspect.services.models import ModerationResult

SAFE = ModerationResult(False, "low", [], "", "")
VIOLATION = ModerationResult(True, "high", [], "合成の理由", "", article_id="11-x")
FAILED = ModerationResult(False, "low", [], "", "", error="RuntimeError: 合成の投稿の抜粋")


class SlackHistory:
    """conversations.history のように、latest より古い投稿を新しい順に返す"""

    def __init__(self, count):
        self.messages = [{"ts": f"{i}.000000", "text": f"合成{i}", "user": "U1"} for i in range(count, 0, -1)]

    def conversations_history(self, latest=None, oldest=None, **kwargs):
        found = [
            m for m in self.messages
            if (latest is None or float(m["ts"]) < float(latest))
            and (oldest is None or float(m["ts"]) > float(oldest))
        ]
        return {"messages": found, "has_more": False}


@pytest.fixture
def env(mocker):
    cfg = SimpleNamespace(
        slack_bot_token="x", openai_api_key="k", openai_model="m", notion_api_key="n",
        notion_db_id="d", notion_articles_db_id="a", notion_ws_list_db_id="w",
        use_mock_openai=False, max_messages_per_invoke=100, sleep_ms=0,
        llm_provider="bedrock", bedrock_model_id="us.amazon.nova-lite-v1:0", aws_region="us-east-1",
    )
    notion = MagicMock()
    notion.check_duplicate_violation.return_value = False
    notion.query_workspace_local_rules.return_value = [{"id": "local-1"}]
    mocker.patch.object(batch, "load_config", return_value=cfg)
    mocker.patch.object(batch, "NotionClient", return_value=notion)
    slack = MagicMock()
    slack.conversations_history.side_effect = SlackHistory(5).conversations_history
    mocker.patch.object(batch, "WebClient", return_value=slack)
    return SimpleNamespace(
        cfg=cfg, notion=notion, slack=slack,
        bedrock=mocker.patch("app_inspect.services.bedrock_client.BedrockChatClient"),
        openai=mocker.patch.object(batch, "OpenAI"),
        moderate=mocker.patch.object(batch, "run_moderation", return_value=SAFE),
        health=mocker.patch.object(batch, "write_health"),
    )


def _run(context=None, **event):
    return batch.lambda_handler({"team_id": "T1", "channel_id": "C1", **event}, context)


def test_all_failures_are_not_reported_as_ok(env, capsys):
    env.moderate.return_value = FAILED
    result = _run()
    assert (result["ok"], result["errors"], result["violations"]) == (False, 5, 0)
    assert env.health.call_args.args == ("app_batch", "エラー", "判定の失敗: 5件")
    out = capsys.readouterr().out
    assert '"error_type":"RuntimeError"' in out
    assert "合成の投稿" not in out


def test_one_failure_does_not_stop_the_rest(env):
    env.moderate.side_effect = [SAFE, FAILED, VIOLATION, SAFE, SAFE]
    result = _run()
    assert (result["scanned"], result["errors"], result["violations"]) == (5, 1, 1)
    env.notion.create_violation_log.assert_called_once()


def test_record_failure_is_counted(env):
    env.moderate.side_effect = [VIOLATION, SAFE, SAFE, SAFE, SAFE]
    env.notion.create_violation_log.return_value = None
    result = _run()
    assert (result["ok"], result["record_errors"]) == (False, 1)
    assert env.health.call_args.args[1:] == ("エラー", "違反ログの作成の失敗: 1件")


def test_success_is_healthy_and_does_not_notify(env):
    """成功なら正常。違反があっても管理チャンネルには知らせない（D10）"""
    env.moderate.side_effect = [VIOLATION, SAFE, SAFE, SAFE, SAFE]
    result = _run()
    assert (result["ok"], result["next_latest"]) == (True, None)
    assert env.health.call_args.args == ("app_batch", "正常", "")
    env.slack.chat_postMessage.assert_not_called()


def test_aborted_run_is_unhealthy(env):
    env.slack.conversations_history.side_effect = RuntimeError("x")
    assert _run()["ok"] is False
    assert env.health.call_args.args == ("app_batch", "エラー", "一括判定の中断: RuntimeError")


def test_dry_run_writes_nothing_to_notion(env):
    env.moderate.side_effect = [VIOLATION, FAILED, SAFE, SAFE, SAFE]
    result = _run(dry_run=True)
    assert (result["ok"], result["errors"], result["violations"]) == (False, 1, 1)
    env.health.assert_not_called()
    env.notion.create_violation_log.assert_not_called()


def test_continuation_reads_every_message_once(env):
    """next_latest を latest に渡していけば、全件を 1 回ずつ読むこと"""
    env.cfg.max_messages_per_invoke = 2
    first = _run()
    second = _run(latest=first["next_latest"])
    third = _run(latest=second["next_latest"])
    assert third["next_latest"] is None
    texts = [c.args[2] for c in env.moderate.call_args_list]
    assert texts == ["合成5", "合成4", "合成3", "合成2", "合成1"]


def test_stops_before_lambda_timeout(env):
    remaining = iter([900_000, 900_000, 60_000])
    context = SimpleNamespace(get_remaining_time_in_millis=lambda: next(remaining))
    result = _run(context)
    assert (result["scanned"], result["next_latest"]) == (2, "4.000000")


def test_oldest_only_is_read_from_the_newest():
    """oldest だけだと Slack は古い側のページから返すため、latest を補うこと"""
    client = MagicMock()
    client.conversations_history.return_value = {"messages": [], "has_more": False}
    list(iter_channel_messages(client, "C1", oldest="100", sleep_ms=0))
    assert float(client.conversations_history.call_args.kwargs["latest"]) > 1_700_000_000


@pytest.mark.parametrize("provider", ["bedrock", "openai"])
def test_judge_uses_provider_and_local_rules(env, provider):
    env.cfg.llm_provider = provider
    _run()
    used, unused = (env.bedrock, env.openai) if provider == "bedrock" else (env.openai, env.bedrock)
    used.assert_called_once()
    unused.assert_not_called()
    assert env.moderate.call_args.args[0] is used.return_value
    assert env.moderate.call_args.kwargs == {"extra_articles": [{"id": "local-1"}]}
