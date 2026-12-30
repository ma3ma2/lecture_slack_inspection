# tests/unit/test_team_allowlist.py
"""A-7: 許可リストの読み取り失敗と「空」を区別する"""

import json
import time

import pytest
from botocore.exceptions import ClientError

import app_admin.handler as admin
import app_oauth.handler as oauth
import common.secret_manager as sm
from common.team_allowlist import add_team_id, parse_team_ids

PARAM = "/slack/oauth/allowed_team_ids"


class FakeSsm:
    """許可リスト 1 件だけを持つ SSM。error を入れると読み取りが失敗する"""

    def __init__(self):
        self.value = ""
        self.error = None
        self.puts = []

    def get_parameter(self, Name, WithDecryption):
        if Name != PARAM:
            return {"Parameter": {"Value": "dummy"}}
        if self.error:
            raise self.error
        return {"Parameter": {"Value": self.value}}

    def put_parameter(self, **kwargs):
        self.puts.append((kwargs["Name"], kwargs["Value"]))


@pytest.fixture
def ssm(monkeypatch):
    fake = FakeSsm()
    monkeypatch.setattr(sm, "_ssm", fake)
    monkeypatch.setattr(sm, "_secrets_cache", {})
    monkeypatch.setenv("OAUTH_ALLOWED_TEAM_IDS_PARAM_NAME", PARAM)
    monkeypatch.setenv("OAUTH_STATE_SECRET_PARAM_NAME", "/state")
    monkeypatch.setenv("SLACK_CLIENT_ID_PARAM_NAME", "/client_id")
    monkeypatch.setenv("SLACK_CLIENT_SECRET_PARAM_NAME", "/client_secret")
    monkeypatch.setenv("SLACK_INSTALLATION_PARAM_PREFIX", "/slack/installation")
    monkeypatch.setenv("SLACK_BOT_SCOPES", "team:read")
    return fake


@pytest.fixture
def slack_posts(monkeypatch):
    calls = []

    class Response:
        ok = True

        def raise_for_status(self):
            return None

        def json(self):
            return {"ok": True, "team": {"id": "T_UNKNOWN"}, "access_token": "xoxb-dummy"}

    def _post(url, **kwargs):
        calls.append(url)
        return Response()

    monkeypatch.setattr(oauth.requests, "post", _post)
    return calls


def _client_error(code):
    return ClientError({"Error": {"Code": code, "Message": "boom"}}, "GetParameter")


READ_ERRORS = [
    _client_error("ThrottlingException"),
    _client_error("AccessDeniedException"),
    _client_error("ParameterNotFound"),
    TimeoutError("timeout"),
]


def _add(team_id):
    resp = admin.lambda_handler({"body": json.dumps({"team_id": team_id})}, None)
    return resp["statusCode"], json.loads(resp["body"])["result"]


def _start():
    return oauth.lambda_handler(
        {
            "path": "/slack/oauth/start",
            "headers": {"Host": "example.com"},
            "queryStringParameters": {"team": "T_UNKNOWN"},
        },
        None,
    )


def _callback():
    state = oauth._sign_state(
        {"iat": int(time.time()), "team": None, "channel": None, "redirect_uri": "https://example.com/cb"}
    )
    return oauth.lambda_handler(
        {"path": "/slack/oauth/callback", "queryStringParameters": {"code": "c", "state": state}}, None
    )


@pytest.mark.parametrize("error", READ_ERRORS)
def test_admin_does_not_overwrite_when_read_fails(ssm, error):
    """読み取りに失敗したら 500 を返し、許可リストを書き換えないこと"""
    ssm.error = error

    assert _add("T333AAAAA") == (500, "error")
    assert ssm.puts == []


@pytest.mark.parametrize("error", READ_ERRORS)
def test_oauth_rejects_when_read_fails(ssm, slack_posts, error):
    """読み取りに失敗したら開始・コールバックとも拒否し、トークンの発行も保存もしないこと"""
    ssm.error = error

    assert _start()["statusCode"] == 500
    assert _callback()["statusCode"] == 500
    assert slack_posts == []
    assert ssm.puts == []


def test_oauth_rejects_when_param_name_is_not_configured(ssm, slack_posts, monkeypatch):
    """パラメータ名が未設定でも「制限なし」にしないこと"""
    monkeypatch.delenv("OAUTH_ALLOWED_TEAM_IDS_PARAM_NAME")

    assert _start()["statusCode"] == 500


@pytest.mark.parametrize("empty", ["", " ", ",", "[]"])
def test_oauth_allows_any_team_when_list_is_empty(ssm, slack_posts, empty):
    """読み取りに成功して空なら、従来どおり誰でもインストールできること（D10）"""
    ssm.value = empty

    assert _start()["statusCode"] == 302
    assert _callback()["statusCode"] == 200
    assert ("/slack/installation/T_UNKNOWN/bot_token", "xoxb-dummy") in ssm.puts


def test_admin_adds_first_team_to_empty_list(ssm):
    """読み取りに成功して空なら、最初の 1 件として追加できること"""
    assert _add("T333AAAAA") == (200, "added")
    assert ssm.puts == [(PARAM, "T333AAAAA")]


def test_admin_keeps_json_array_format(ssm):
    """JSON 配列形式の許可リストは、既存のチームと形式を保って追加すること"""
    ssm.value = '["T111AAAAA", "T222AAAAA"]'

    assert _add("T333AAAAA") == (200, "added")
    [(name, value)] = ssm.puts
    assert name == PARAM
    assert json.loads(value) == ["T111AAAAA", "T222AAAAA", "T333AAAAA"]


def test_admin_detects_duplicate_in_json_array(ssm):
    """JSON 配列形式でも重複を見分け、書き込まないこと"""
    ssm.value = '["T111AAAAA"]'

    assert _add("T111AAAAA") == (200, "duplicate")
    assert ssm.puts == []


def test_broken_json_array_is_not_overwritten_or_treated_as_unrestricted(ssm, slack_posts):
    """壊れた JSON 配列は、追加を中止しインストールを拒否すること"""
    ssm.value = '["T111AAAAA", '

    assert _add("T333AAAAA") == (500, "error")
    assert _start()["statusCode"] == 500
    assert ssm.puts == []


def test_non_string_entry_is_rejected():
    """文字列以外の要素を team_id として扱わないこと"""
    with pytest.raises(ValueError):
        parse_team_ids('["T111", null]')


def test_add_team_id_keeps_csv_format():
    """カンマ区切りの許可リストは、カンマ区切りのまま追加すること"""
    assert add_team_id("T222, T111", "T333") == "T111,T222,T333"
