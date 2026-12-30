# tests/unit/test_parameter_store_write_failure.py
"""A-8: SSM への保存失敗を成功として扱わない"""

import json
import time

import pytest
from botocore.exceptions import ClientError

import app_admin.handler as admin
import app_oauth.handler as oauth
import common.secret_manager as sm

TOKEN = "xoxb-dummy-value"


class FailingSsm:
    """fail_on で終わる名前の保存だけが失敗する SSM"""

    def __init__(self, fail_on):
        self.fail_on = fail_on

    def get_parameter(self, Name, WithDecryption):
        return {"Parameter": {"Value": "T111AAAAA" if Name == "/allowed" else "dummy"}}

    def put_parameter(self, Name, Value, **kwargs):
        if Name.endswith(self.fail_on):
            # AWS の検証エラーは、渡した値を文言に含むことがある
            raise ClientError(
                {"Error": {"Code": "ValidationException", "Message": f"Value '{Value}' is invalid"}},
                "PutParameter",
            )


@pytest.fixture
def use_ssm(monkeypatch):
    monkeypatch.setattr(sm, "_secrets_cache", {})
    monkeypatch.setenv("OAUTH_ALLOWED_TEAM_IDS_PARAM_NAME", "/allowed")
    monkeypatch.setenv("OAUTH_STATE_SECRET_PARAM_NAME", "/state")
    monkeypatch.setenv("SLACK_CLIENT_ID_PARAM_NAME", "/client_id")
    monkeypatch.setenv("SLACK_CLIENT_SECRET_PARAM_NAME", "/client_secret")
    return lambda fail_on: monkeypatch.setattr(sm, "_ssm", FailingSsm(fail_on))


def test_put_failure_is_raised_without_the_value(use_ssm):
    """保存の失敗は例外になり、文言に保存しようとした値を含まないこと"""
    use_ssm("/x")

    with pytest.raises(sm.ParameterStoreError) as exc_info:
        sm.put_secure_parameter("/x", TOKEN)

    assert "ValidationException" in str(exc_info.value)
    assert TOKEN not in str(exc_info.value)


def test_admin_returns_error_when_save_fails(use_ssm):
    """許可リストを保存できなければ added を返さないこと"""
    use_ssm("/allowed")

    resp = admin.lambda_handler({"body": json.dumps({"team_id": "T333AAAAA"})}, None)

    assert resp["statusCode"] == 500
    assert json.loads(resp["body"]) == {"result": "error"}


@pytest.mark.parametrize("fail_on", ["/bot_token", "/alert_channel_id", "/installed_at"])
def test_oauth_does_not_report_completion_when_save_fails(use_ssm, monkeypatch, capsys, fail_on):
    """どの項目の保存に失敗しても、完了表示もテスト通知も出さず、トークンをログに残さないこと"""
    use_ssm(fail_on)
    posts = []

    class Response:
        ok = True

        def raise_for_status(self):
            return None

        def json(self):
            return {"ok": True, "team": {"id": "T111AAAAA"}, "access_token": TOKEN}

    monkeypatch.setattr(oauth.requests, "post", lambda url, **kwargs: posts.append(url) or Response())
    state = oauth._sign_state(
        {"iat": int(time.time()), "team": None, "channel": "C111", "redirect_uri": "https://example.com/cb"}
    )

    resp = oauth.lambda_handler(
        {"path": "/slack/oauth/callback", "queryStringParameters": {"code": "c", "state": state}}, None
    )

    assert resp["statusCode"] == 500
    assert "completed" not in resp["body"]
    # テスト通知も失効も呼ばず、トークンの交換だけ
    assert posts == ["https://slack.com/api/oauth.v2.access"]
    assert TOKEN not in capsys.readouterr().out
