"""ヘルスの 正常/エラー を、応答の body ではなく処理結果で決める (ISS-15、O-8 M-5)"""
import json

import pytest

from app_inspect.handler import lambda_handler as inspect_handler
from app_inspect.services.models import ModerationResult
from app_remind import handler as remind

SAFE = ModerationResult(False, "low", [], "", "")
VIOLATION = ModerationResult(True, "high", [], "合成の理由", "")
UNDETERMINED = ModerationResult(False, "low", [], "", "", error="RuntimeError: down")
ACTIVE_PAGE = {"id": "p1", "properties": {"対応ステータス": {"select": {"name": "警告済み"}}}}


@pytest.fixture
def run_inspect(mock_external_services, mock_config, mocker):
    mock_external_services["signature"].is_valid_request.return_value = True
    write_health = mocker.patch("app_inspect.handler.write_health")

    def run(result, edited=False):
        mocker.patch("app_inspect.handler.run_moderation", return_value=result)
        message = {"user": "U1", "text": "合成の投稿", "ts": "1.1"}
        event = {"type": "message", "channel": "C1"}
        event.update({"subtype": "message_changed", "message": message} if edited else message)
        body = {"type": "event_callback", "team_id": "T1", "event": event}
        resp = inspect_handler({"headers": {}, "body": json.dumps(body)}, None)
        assert resp["statusCode"] == 200
        assert set(resp) == {"statusCode", "body"}
        write_health.assert_called_once()
        return write_health.call_args.args[1:]

    return run


@pytest.mark.parametrize("edited", [False, True])
@pytest.mark.parametrize("record_flag", [False, True])
def test_undetermined_is_error_although_body_is_ok(run_inspect, mock_config, edited, record_flag):
    mock_config.record_detection_failure = record_flag
    assert run_inspect(UNDETERMINED, edited) == ("エラー", "判定不能")


@pytest.mark.parametrize("result", [SAFE, VIOLATION])
def test_success_is_healthy(run_inspect, result):
    assert run_inspect(result) == ("正常",)


@pytest.mark.parametrize("edited", [False, True])
@pytest.mark.parametrize(
    "service, method, config, message",
    [
        ("notion", "create_violation_log", {"return_value": None}, "違反ログの作成に失敗"),
        ("notion", "update_admin_notification", {"return_value": False}, "通知先の保存に失敗"),
        ("slack", "chat_postMessage", {"side_effect": TimeoutError("x")}, "記録・通知の処理に失敗: TimeoutError"),
    ],
)
def test_handled_failure_is_error(
    run_inspect, mock_external_services, edited, service, method, config, message,
):
    mock_external_services["notion"].find_violation_by_message_ts.return_value = None
    getattr(mock_external_services[service], method).configure_mock(**config)
    assert run_inspect(VIOLATION, edited) == ("エラー", message)


def test_close_failure_is_error(run_inspect, mock_external_services):
    notion = mock_external_services["notion"]
    notion.find_violation_by_message_ts.return_value = ACTIVE_PAGE
    notion.mark_closed_by_edit.return_value = False
    assert run_inspect(SAFE, edited=True) == ("エラー", "対応終了への更新に失敗")


@pytest.mark.parametrize(
    "reminders, deletion, recovery, expected",
    [
        ({"errors": 0}, {"errors": 0}, {"errors": 0}, ("正常",)),
        ({"errors": 2}, {"errors": 0}, {"errors": 0}, ("エラー", "48h経過チェックの失敗: 2件")),
        ({"errors": 0}, {"errors": 1}, {"errors": 3},
         ("エラー", "削除チェックの失敗: 1件 / 未通知の違反の回収の失敗: 3件")),
        ({"errors": 0, "expired_unnotified": 1}, {"errors": 0}, {"errors": 0},
         ("エラー", "通知先が無く通知できなかった期限超過: 1件")),
    ],
)
def test_remind_health_uses_error_counts(mocker, reminders, deletion, recovery, expected):
    mocker.patch.object(remind, "load_config")
    mocker.patch.object(remind, "NotionClient")
    mocker.patch.object(remind, "process_reminders", return_value=reminders)
    mocker.patch.object(remind, "process_deletion_check", return_value=deletion)
    mocker.patch.object(remind, "process_unnotified", return_value=recovery)
    write_health = mocker.patch.object(remind, "write_health")
    assert remind.lambda_handler({}, None)["statusCode"] == 200
    assert write_health.call_args.args[1:] == expected
