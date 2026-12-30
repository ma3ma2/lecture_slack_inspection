"""ボタンを押したあと、次の状態で押せるボタンだけを残す (O-8 M-2)"""
import json
from unittest.mock import MagicMock

import pytest

from app_alert.services.actions import (
    handle_approve_violation,
    handle_close_violation,
    handle_dismiss_violation,
    handle_retry_record,
    handle_rewarn_violation,
    parse_action_context,
)
from app_remind.components.slack_ui import build_48h_alert_blocks
from common.notion_client import NotionClient
from common.violation_alert_ui import build_violation_alert_blocks

VALUE = json.dumps({"notion_page_id": "p1", "origin_channel": "C_ORIGIN", "origin_ts": "1.0"})
BLOCKS_48H = build_48h_alert_blocks(
    post_link=None, post_text="合成の投稿", poster=None, origin_channel_id="C_ORIGIN", button_value=VALUE,
)
BLOCKS_FIRST = build_violation_alert_blocks(
    author_user_id=None, author_display=None, origin_channel_id="C_ORIGIN", post_link=None, post_ts=None,
    post_text="合成の投稿", detection_method="LLM", confidence=None, rationale="合成", guideline_article=None,
    categories=None, button_value=VALUE,
)


@pytest.fixture
def notion():
    mock = MagicMock(spec=NotionClient)
    for name in ("update_status", "update_rewarn_info", "mark_closed"):
        getattr(mock, name).return_value = True
    return mock


@pytest.fixture
def slack():
    return MagicMock()


def _buttons(blocks):
    return {e["action_id"]: e for b in blocks if b["type"] == "actions" for e in b["elements"]}


def _press(action_id, blocks):
    """表示中の blocks にあるボタンを押したときの context"""
    return parse_action_context({
        "type": "block_actions",
        "container": {"channel_id": "C_ADMIN", "message_ts": "2.0", "thread_ts": "1.5"},
        "message": {"blocks": blocks},
        "actions": [{"action_id": action_id, "value": _buttons(blocks)[action_id]["value"]}],
    })


def _shown(slack):
    return slack.chat_update.call_args.kwargs["blocks"]


def test_close_is_available_after_rewarn(notion, slack):
    notion.get_status.return_value = "期限超過"
    assert handle_rewarn_violation(_press("rewarn_violation", BLOCKS_48H), slack, notion, "U1") is True
    shown = _shown(slack)
    assert _buttons(shown) == {"close_violation": _buttons(BLOCKS_48H)["close_violation"]}
    # 再警告のテンプレートの選択は、もう使わないので消える
    assert not any("accessory" in b for b in shown)

    notion.get_status.return_value = "再警告済み"
    assert handle_close_violation(_press("close_violation", shown), slack, notion, "U1") is True
    notion.mark_closed.assert_called_once()
    assert _buttons(_shown(slack)) == {}
    assert len([b for b in _shown(slack) if b["type"] == "context"]) == 1


@pytest.mark.parametrize(
    "handler, action_id, blocks, status",
    [
        (handle_close_violation, "close_violation", BLOCKS_48H, "期限超過"),
        (handle_approve_violation, "approve_violation", BLOCKS_FIRST, "未対応"),
        (handle_dismiss_violation, "dismiss_violation", BLOCKS_FIRST, "未対応"),
    ],
)
def test_no_button_remains_when_nothing_is_allowed(handler, action_id, blocks, status, notion, slack):
    notion.get_status.return_value = status
    assert handler(_press(action_id, blocks), slack, notion, "U1") is True
    assert _buttons(_shown(slack)) == {}


@pytest.mark.parametrize("status, remaining", [("再警告済み", {"close_violation"}), ("対応終了", set())])
def test_already_processed_shows_buttons_for_current_status(status, remaining, notion, slack):
    """表示が古いまま押されたときも、今のステータスで押せるボタンだけにする"""
    notion.get_status.return_value = status
    assert handle_rewarn_violation(_press("rewarn_violation", BLOCKS_48H), slack, notion, "U1") is True
    assert set(_buttons(_shown(slack))) == remaining
    assert "再警告テンプレート" not in json.dumps(_shown(slack), ensure_ascii=False)


def test_close_survives_record_failure_and_retry(notion, slack):
    notion.get_status.return_value = "期限超過"
    notion.update_rewarn_info.return_value = False
    assert handle_rewarn_violation(_press("rewarn_violation", BLOCKS_48H), slack, notion, "U1") is False
    pending = _shown(slack)
    assert list(_buttons(pending)) == ["retry_record", "close_violation"]

    notion.update_rewarn_info.return_value = True
    assert handle_retry_record(_press("retry_record", pending), slack, notion, "U1") is True
    assert set(_buttons(_shown(slack))) == {"close_violation"}


def test_failed_message_update_offers_close_in_thread(notion, slack):
    notion.get_status.return_value = "期限超過"
    slack.chat_update.side_effect = RuntimeError("x")
    assert handle_rewarn_violation(_press("rewarn_violation", BLOCKS_48H), slack, notion, "U1") is False
    (notice,) = [
        c.kwargs for c in slack.chat_postMessage.call_args_list if c.kwargs["channel"] == "C_ADMIN"
    ]
    assert set(_buttons(notice["blocks"])) == {"close_violation"}
