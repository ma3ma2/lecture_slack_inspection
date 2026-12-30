"""テンプレート DB が空のときのアラートと、既定 option を選んだときの Lambda B の挙動（issue #25）"""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app_alert.handler import lambda_handler as alert_handler
from app_inspect.components.slack_notifier import send_new_violation_alert
from app_inspect.services.models import ModerationResult, SlackIdentity
from app_remind.services.reminder import _send_48h_notification
from common.observability import build_context
from common.template_manager import DEFAULT_TEMPLATE_OPTION_VALUE, FALLBACK_TEMPLATES


def _template_select(blocks: list, block_id: str) -> dict:
    return next(b for b in blocks if b.get("block_id") == block_id)["accessory"]


def _assert_values_not_empty(select: dict) -> None:
    assert select["options"]
    assert all(o["value"] for o in select["options"])
    assert select["initial_option"]["value"]
    assert select["initial_option"] in select["options"]


def _send_alert(mocker, *, template_db_id: str = "tmpl-db", **get_options) -> list:
    mocker.patch("app_inspect.components.slack_notifier.get_template_options", **get_options)
    slack = MagicMock()
    send_new_violation_alert(
        context=build_context({}, None, service="app_inspect"),
        slack_client=slack,
        cfg=SimpleNamespace(
            notion_api_key="key",
            notion_template_db_id=template_db_id,
            use_mock_openai=False,
            alert_private_channel_id="C_ADMIN",
        ),
        trace_id="trace",
        identity=MagicMock(spec=SlackIdentity, profile_name="user"),
        raw_user_id="U1",
        raw_channel_id="C_ORIGIN",
        message_ts="1700000000.12345",
        post_text="dummy",
        post_link=None,
        notion_page_id="page-1",
        article_display_name=None,
        result=MagicMock(
            spec=ModerationResult, rationale="dummy", confidence=0.9, categories=[]
        ),
    )
    return slack.chat_postMessage.call_args.kwargs["blocks"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"return_value": []},
        {"return_value": [{"page_id": "p-re", "name": "再", "usage": "再警告"}]},
        {"side_effect": RuntimeError("fetch failed")},
        {"template_db_id": "", "return_value": []},
    ],
    ids=["db_empty", "no_warning_usage", "fetch_error", "db_not_configured"],
)
def test_alert_option_values_are_not_empty_without_templates(mocker, kwargs):
    select = _template_select(_send_alert(mocker, **kwargs), "warning_template")

    _assert_values_not_empty(select)
    assert [o["value"] for o in select["options"]] == [DEFAULT_TEMPLATE_OPTION_VALUE]


def test_alert_template_select_is_unchanged_with_templates(mocker):
    blocks = _send_alert(
        mocker,
        return_value=[
            {"page_id": "p-1", "name": "標準警告", "usage": "警告"},
            {"page_id": "p-re", "name": "再", "usage": "再警告"},
            {"page_id": "p-2", "name": "別の警告", "usage": "警告"},
        ],
    )

    first = {"text": {"type": "plain_text", "text": "標準警告"}, "value": "p-1"}
    second = {"text": {"type": "plain_text", "text": "別の警告"}, "value": "p-2"}
    assert _template_select(blocks, "warning_template") == {
        "type": "static_select",
        "action_id": "warning_template_select",
        "placeholder": {"type": "plain_text", "text": "テンプレを選択"},
        "options": [first, second],
        "initial_option": first,
    }


def _click(load_contract_fixture, to_apigw_form_event, action_id: str, selected: str) -> dict:
    payload = load_contract_fixture("interactivity_button_click_approve.json")
    payload = json.loads(json.dumps(payload))
    payload["actions"][0]["action_id"] = action_id
    payload["container"] = {"channel_id": "C_PRIVATE", "message_ts": "1700000001.00001"}
    payload["state"] = {
        "values": {"tmpl": {"select": {"selected_option": {"value": selected}}}}
    }
    return to_apigw_form_event(payload)


@pytest.fixture
def alert_env(mock_external_services, mock_config, mocker):
    mock_external_services["signature"].is_valid_request.return_value = True
    mocker.patch("common.template_manager.get_templates", return_value={})
    get_page = mocker.patch(
        "common.template_manager.get_template_by_page_id", return_value="選択した本文"
    )
    return SimpleNamespace(
        slack=mock_external_services["slack"],
        notion=mock_external_services["notion"],
        get_page=get_page,
    )


def test_approve_with_default_option_uses_fallback_and_writes_no_relation(
    alert_env, load_contract_fixture, to_apigw_form_event
):
    event = _click(
        load_contract_fixture, to_apigw_form_event,
        "approve_violation", DEFAULT_TEMPLATE_OPTION_VALUE,
    )
    assert alert_handler(event, {})["statusCode"] == 200

    assert alert_env.slack.chat_postMessage.call_args.kwargs["text"] == FALLBACK_TEMPLATES["警告"]
    alert_env.get_page.assert_not_called()
    assert alert_env.notion.update_status.call_args.args[1] == "警告済み"
    alert_env.notion.set_template_relation.assert_not_called()


def test_approve_with_real_template_still_writes_relation(
    alert_env, load_contract_fixture, to_apigw_form_event
):
    event = _click(load_contract_fixture, to_apigw_form_event, "approve_violation", "p-1")
    assert alert_handler(event, {})["statusCode"] == 200

    assert alert_env.slack.chat_postMessage.call_args.kwargs["text"] == "選択した本文"
    alert_env.notion.set_template_relation.assert_called_once()
    assert alert_env.notion.set_template_relation.call_args.args[1] == "p-1"


def _send_48h(mocker, options: list) -> dict:
    mocker.patch("app_remind.services.reminder.get_template_options", return_value=options)
    slack, notion = MagicMock(), MagicMock()
    notion.parse_slack_link.return_value = ("C_ORIGIN", "1700000000.12345")
    _send_48h_notification(
        slack, notion,
        fields={"admin_channel_id": "C_ADMIN", "admin_message_ts": "1700000001.00001"},
        page_id="page-1",
        notion_api_key="key",
        template_db_id="tmpl-db",
    )
    return _template_select(slack.chat_postMessage.call_args.kwargs["blocks"], "rewarn_template")


@pytest.mark.parametrize(
    "options",
    [[], [{"page_id": "p-1", "name": "標準警告", "usage": "警告"}]],
    ids=["db_empty", "no_rewarn_usage"],
)
def test_48h_option_values_are_not_empty_without_templates(mocker, options):
    select = _send_48h(mocker, options)

    _assert_values_not_empty(select)
    assert [o["value"] for o in select["options"]] == [DEFAULT_TEMPLATE_OPTION_VALUE]


def test_48h_template_select_is_unchanged_with_templates(mocker):
    select = _send_48h(mocker, [{"page_id": "p-re", "name": "再", "usage": "再警告"}])

    option = {"text": {"type": "plain_text", "text": "再"}, "value": "p-re"}
    assert select["options"] == [option]
    assert select["initial_option"] == option


def test_rewarn_with_default_option_uses_fallback_and_writes_no_relation(
    alert_env, load_contract_fixture, to_apigw_form_event
):
    alert_env.notion.get_status.return_value = "期限超過"
    event = _click(
        load_contract_fixture, to_apigw_form_event,
        "rewarn_violation", DEFAULT_TEMPLATE_OPTION_VALUE,
    )
    assert alert_handler(event, {})["statusCode"] == 200

    assert alert_env.slack.chat_postMessage.call_args.kwargs["text"] == FALLBACK_TEMPLATES["再警告"]
    alert_env.get_page.assert_not_called()
    assert alert_env.notion.update_rewarn_info.call_args.kwargs["template_page_id"] == ""
