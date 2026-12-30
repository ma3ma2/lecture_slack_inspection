"""L-3: 重複の確認と作成の間に、別の実行が同じ投稿を記録したとき"""
import json
from unittest.mock import MagicMock

import pytest

from app_inspect.handler import lambda_handler
from app_inspect.services.models import ModerationResult
from common.notion_client import NotionClient

TS = "1700000500.000200"
LINK = "https://ws.slack.com/archives/C1/p1700000500000200"
OTHER_CHANNEL = "https://ws.slack.com/archives/C2/p1700000500000200"
T0, T1 = "2026-01-01T00:00:00.000Z", "2026-01-01T00:01:00.000Z"


def _page(page_id, created=T0, link=LINK, notified=False, method="LunaVerify"):
    return {
        "id": page_id,
        "created_time": created,
        "properties": {
            "投稿リンク": {"url": link},
            "検出方法": {"select": {"name": method}},
            "通知メッセージTS": {"rich_text": [{"plain_text": "1.1"}] if notified else []},
        },
    }


def _superseded(mocker, own_id, pages):
    client = NotionClient("k", "db")
    mocker.patch.object(client, "_query", return_value=pages)
    return client.is_superseded(own_id, TS, LINK)


@pytest.mark.parametrize("a, b, kept", [
    (_page("a", T0), _page("b", T1), "a"),
    (_page("a", T1), _page("b", T0), "b"),
    (_page("a", T0), _page("b", T0), "a"),  # 作成日時は分単位なので同時刻がありうる
])
def test_exactly_one_record_is_kept(mocker, a, b, kept):
    """双方が互いを見つけたとき、必ず片方だけが残ること"""
    remaining = [i for i in ("a", "b") if not _superseded(mocker, i, [a, b])]
    assert remaining == [kept]


def test_notified_record_wins(mocker):
    """先に通知まで済んだ記録があれば、順序に関係なく譲ること"""
    assert _superseded(mocker, "a", [_page("a", T0), _page("b", T1, notified=True)]) is True


@pytest.mark.parametrize("pages", [
    [],
    [_page("b")],
    [_page("b"), _page("a", T0, link=OTHER_CHANNEL)],
    [_page("b"), _page("a", T0, link=None)],
    [_page("b", T1), _page("a", T0, method="バッチLLM")],
    [_page("a", T0)],  # 自分の記録がまだ検索に出ない
])
def test_record_is_kept_when_not_a_known_duplicate(mocker, pages):
    """別チャンネル・一括判定の記録や、順序を決められない場合は、見逃さないよう残すこと"""
    assert _superseded(mocker, "b", pages) is False


def test_record_is_kept_when_recheck_fails(mocker):
    client = NotionClient("k", "db")
    mocker.patch.object(client, "_query", side_effect=RuntimeError("down"))
    assert client.is_superseded("a", TS, LINK) is False


@pytest.mark.parametrize("status_ok", [True, False])
def test_archive_page(mocker, status_ok):
    patch = mocker.patch("common.notion_client.requests.patch", return_value=MagicMock(ok=status_ok))
    assert NotionClient("k", "db").archive_page("p1") is status_ok
    assert patch.call_args.args[0].endswith("/pages/p1")
    assert patch.call_args.kwargs["json"] == {"archived": True}


@pytest.mark.parametrize("archived, health", [
    (True, ("正常",)), (False, ("エラー", "重複した違反ログの取り消しに失敗")),
])
def test_superseded_record_is_withdrawn_without_alert(
    mock_external_services, mock_config, mocker, archived, health,
):
    """譲る側は自分の記録だけを取り消し、通知しないこと"""
    mock_external_services["signature"].is_valid_request.return_value = True
    notion, slack = mock_external_services["notion"], mock_external_services["slack"]
    notion.create_violation_log.return_value = "mine"
    notion.is_superseded.return_value = True
    notion.archive_page.return_value = archived
    mocker.patch(
        "app_inspect.handler.run_moderation", return_value=ModerationResult(True, "high", [], "r", ""),
    )
    write_health = mocker.patch("app_inspect.handler.write_health")
    event = {"type": "message", "channel": "C1", "user": "U1", "text": "合成の投稿", "ts": TS}
    body = json.dumps({"type": "event_callback", "team_id": "T1", "event": event})

    assert lambda_handler({"headers": {}, "body": body}, None)["body"] == "duplicate"

    notion.archive_page.assert_called_once_with("mine")
    slack.chat_postMessage.assert_not_called()
    assert write_health.call_args.args[1:] == health
