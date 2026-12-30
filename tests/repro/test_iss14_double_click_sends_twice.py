"""ISS-14 ボタンの二重押しで警告が二重に送られる（修正済み）。押した人の権限を確かめない。終わったレコードのボタンが残る

docs/requirements/issues.md: ISS-14 ボタンの二重押し・権限・残ったボタン
#30 で直したため、押し直しでは再送しないことを固定する。
"""

from unittest.mock import MagicMock

from common.notion_client import NotionClient
from app_alert.services.actions import parse_action_context, handle_approve_violation


def test_double_click_approve_sends_warning_once(
    load_contract_fixture, mocker
):
    """同じ ActionContext で handle_approve_violation を 2 回呼んだとき、2 回目は Notion のステータスを見て送信しないことを確かめる。"""
    payload = load_contract_fixture("interactivity_button_click_approve.json")
    context = parse_action_context(payload)
    assert context is not None

    mock_slack = MagicMock()
    mock_notion = MagicMock(spec=NotionClient)
    mock_notion.get_status.side_effect = ["未対応", "警告済み"]
    mock_notion.update_status.return_value = True

    mocker.patch("app_alert.services.actions.resolve_template", return_value="警告テンプレート本文")

    res1 = handle_approve_violation(
        context=context,
        slack=mock_slack,
        notion=mock_notion,
        responder_id="U_ADMIN_01",
    )
    res2 = handle_approve_violation(
        context=context,
        slack=mock_slack,
        notion=mock_notion,
        responder_id="U_ADMIN_01",
    )

    assert res1 is True
    assert res2 is True

    # 元投稿への警告は1回だけ
    mock_slack.chat_postMessage.assert_called_once()
    kwargs = mock_slack.chat_postMessage.call_args.kwargs
    assert kwargs["channel"] == "C_ORIGIN"
    assert kwargs["thread_ts"] == "1700000000.12345"
    mock_notion.update_status.assert_called_once()
