# tests/unit/test_oauth_incomplete_payload.py
"""A-9: team の無い OAuth 応答でトークンをログに残さず、失効させる"""

import pytest

import app_oauth.handler as oauth

BOT_TOKEN = "xoxb-dummy-bot"
USER_TOKEN = "xoxp-dummy-user"


@pytest.mark.parametrize(
    "payload, revoked",
    [
        ({"ok": True, "team": None, "enterprise": {"id": "E1"}, "access_token": BOT_TOKEN}, [BOT_TOKEN]),
        ({"ok": True, "access_token": BOT_TOKEN, "authed_user": {"access_token": USER_TOKEN}}, [BOT_TOKEN, USER_TOKEN]),
        ({"ok": True, "team": {"id": "T1"}, "authed_user": {"id": "U1"}}, []),
        ({"ok": True, "access_token": BOT_TOKEN, "authed_user": "U1"}, [BOT_TOKEN]),
    ],
)
def test_incomplete_payload_logs_only_keys_and_revokes(monkeypatch, capsys, payload, revoked):
    """応答が不完全なら、キー名だけを記録し、発行済みのトークンを失効させ、何も保存しないこと"""
    revoke_calls = []
    put_calls = []

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return payload

    def _post(url, **kwargs):
        if url.endswith("auth.revoke"):
            revoke_calls.append(kwargs["headers"]["Authorization"].removeprefix("Bearer "))
        return Response()

    monkeypatch.setattr(oauth.requests, "post", _post)
    monkeypatch.setattr(oauth, "get_secret", lambda name: "dummy")
    monkeypatch.setattr(oauth, "_allowed_team_ids", lambda: set())
    monkeypatch.setattr(oauth, "_verify_state", lambda state: {"redirect_uri": "https://example.com/cb"})
    monkeypatch.setattr(oauth, "put_secure_parameter", lambda *args: put_calls.append(args))

    resp = oauth.lambda_handler(
        {"path": "/slack/oauth/callback", "queryStringParameters": {"code": "c", "state": "s"}}, None
    )

    out = capsys.readouterr().out
    assert resp["statusCode"] == 500
    assert revoke_calls == revoked
    assert put_calls == []
    assert '"payload_keys"' in out
    assert BOT_TOKEN not in out + resp["body"]
    assert USER_TOKEN not in out + resp["body"]


def test_revoke_failure_logs_only_error_code(monkeypatch, capsys):
    """HTTP 200 でも ok: false なら失効の失敗を記録し、応答本文とトークン値は出さないこと"""

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"ok": False, "error": "invalid_auth", "detail": f"response body {BOT_TOKEN}"}

    monkeypatch.setattr(oauth.requests, "post", lambda *args, **kwargs: Response())

    oauth._revoke_token(BOT_TOKEN)

    out = capsys.readouterr().out
    assert '"level":"ERROR"' in out
    assert '"error_message":"invalid_auth"' in out
    assert "response body" not in out
    assert BOT_TOKEN not in out
