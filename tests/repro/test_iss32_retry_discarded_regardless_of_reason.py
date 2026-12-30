"""
ISS-32: Slack の送り直しは、理由（x-slack-retry-reason）が http_timeout のときだけ捨てる（#33 で修正）
docs/requirements/issues.md の該当の節: ## 詳細 > ### ISS-32 送り直しを理由を見ずに捨てる

以前は理由を見ずにすべて捨て、最初の 1 回が届かなかった投稿を一度も判定しなかった。
"""

import json
from unittest.mock import MagicMock

import pytest

from app_inspect.handler import lambda_handler
from app_inspect.services.models import ModerationResult
from common.notion_client import NotionClient

POST = "合成の投稿です"
SAFE = ModerationResult(False, "low", [], "合成の判定理由", "")
VIOLATION = ModerationResult(True, "high", [], "合成の判定理由", "")


def _event(headers=None):
    message = {"type": "message", "channel": "C1", "user": "U1", "text": POST, "ts": "1700000500.000200"}
    return {
        "headers": {"content-type": "application/json", **(headers or {})},
        "body": json.dumps({"type": "event_callback", "team_id": "T1", "event": message}),
    }


def _retry(reason):
    headers = {"X-Slack-Retry-Num": "1"}
    if reason is not None:
        headers["X-Slack-Retry-Reason"] = reason
    return _event(headers)


def _retry_log(capsys):
    out = capsys.readouterr().out
    assert POST not in out
    assert "合成の判定理由" not in out
    entries = [json.loads(line) for line in out.splitlines() if '"action":"retry_' in line]
    return [(e["action"], e["retry_num"], e["retry_reason"]) for e in entries]


def test_timeout_retry_is_discarded(mock_external_services, mock_config, mocker, capsys):
    """http_timeout は最初の 1 回が動いているので、署名検証も判定もせずに 200 で終わることを確認。"""
    moderation = mocker.patch("app_inspect.handler.run_moderation")

    assert lambda_handler(_retry("http_timeout"), {}) == {"statusCode": 200, "body": "ok"}

    mock_external_services["signature"].is_valid_request.assert_not_called()
    moderation.assert_not_called()
    assert _retry_log(capsys) == [("retry_skip", "1", "http_timeout")]


@pytest.mark.parametrize("reason", [
    "connection_failed", "http_error", "ssl_error", "too_many_redirects", "unknown_error", None,
])
def test_other_retries_are_judged(mock_external_services, mock_config, mocker, capsys, reason):
    """http_timeout 以外（理由が無い場合も含む）は、署名を確かめて判定することを確認。"""
    mock_external_services["signature"].is_valid_request.return_value = True
    moderation = mocker.patch("app_inspect.handler.run_moderation", return_value=SAFE)

    assert lambda_handler(_retry(reason), {})["statusCode"] == 200

    mock_external_services["signature"].is_valid_request.assert_called_once()
    moderation.assert_called_once()
    assert _retry_log(capsys) == [("retry_process", "1", reason or "")]


def test_retry_with_invalid_signature_is_rejected(mock_external_services, mock_config, mocker):
    """送り直しでも、署名が正しくなければ判定しないことを確認。"""
    moderation = mocker.patch("app_inspect.handler.run_moderation")
    assert lambda_handler(_retry("http_error"), {})["statusCode"] == 401
    moderation.assert_not_called()


def test_first_delivery_is_judged_without_retry_log(mock_external_services, mock_config, mocker, capsys):
    """送り直しのヘッダーが無ければ、1 回目として処理することを確認。"""
    mock_external_services["signature"].is_valid_request.return_value = True
    moderation = mocker.patch("app_inspect.handler.run_moderation", return_value=SAFE)
    lambda_handler(_event(), {})
    moderation.assert_called_once()
    assert _retry_log(capsys) == []


def test_retry_after_completed_delivery_adds_no_record(mock_external_services, mock_config, mocker):
    """最初の 1 回が処理済みなら、Message_TS の重複チェックで記録も通知も増えないことを確認。"""
    records = []

    def notion_post(url, json=None, **kwargs):
        resp = MagicMock(ok=True)
        if url.endswith("/pages"):
            records.append({"id": f"p{len(records)}", "properties": json["properties"]})
            resp.json.return_value = {"id": records[-1]["id"]}
            return resp
        condition = json.get("filter", {})
        found = []
        if condition.get("property") == "Message_TS":
            found = [
                {"id": r["id"], "properties": {}} for r in records
                if r["properties"]["Message_TS"]["rich_text"][0]["text"]["content"]
                == condition["rich_text"]["equals"]
            ]
        resp.json.return_value = {"results": found, "has_more": False}
        return resp

    mocker.patch("common.notion_client.requests.post", side_effect=notion_post)
    mocker.patch("common.notion_client.requests.patch", return_value=MagicMock(ok=True))
    mocker.patch("app_inspect.handler.NotionClient", return_value=NotionClient("k", "db"))
    mock_external_services["signature"].is_valid_request.return_value = True
    moderation = mocker.patch("app_inspect.handler.run_moderation", return_value=VIOLATION)
    slack = mock_external_services["slack"]
    slack.chat_postMessage.return_value = {"ok": True, "ts": "2.0"}
    slack.chat_getPermalink.return_value = {
        "permalink": "https://ws.slack.com/archives/C1/p1700000500000200",
    }

    assert lambda_handler(_event(), {})["body"] == "ok"
    assert lambda_handler(_retry("connection_failed"), {})["body"] == "duplicate"

    assert moderation.call_count == 2
    assert len(records) == 1
    slack.chat_postMessage.assert_called_once()
