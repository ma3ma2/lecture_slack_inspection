"""Lambda D (app_remind): EventBridgeトリガーで 48h経過通知・削除検知・未通知の違反の回収"""

import os
from typing import Any, Callable

from slack_sdk import WebClient

from common.observability import build_context, log_info, log_error, emit_metric, Timer
from common.notion_client import NotionClient
from common.secret_manager import get_secret
from common.health import write_health
from .services.config import load_config
from .services.reminder import process_reminders, process_deletion_check, process_unnotified

SERVICE = "app_remind"


def _build_workspace_clients() -> dict[str, WebClient]:
    """SLACK_BOT_TOKEN__{workspace}_PARAM_NAME 形式のSSMパラメータから
    ワークスペース別クライアントを構築する"""
    workspace_clients: dict[str, WebClient] = {}

    for key in os.environ:
        if key.startswith("SLACK_BOT_TOKEN__") and key.endswith("_PARAM_NAME"):
            workspace = key.removeprefix("SLACK_BOT_TOKEN__").removesuffix("_PARAM_NAME").lower()
            token = get_secret(key)
            if token:
                workspace_clients[workspace] = WebClient(token=token)

    return workspace_clients


def _run_stage(ctx: Any, action: str, stage: Callable[[], dict[str, int]]) -> dict[str, int]:
    """処理の 1 段を実行する。段ごと失敗しても、残りの段を止めずに失敗 1 件として数える"""
    try:
        return stage()
    except Exception as e:
        log_error(ctx, action=action, error=e)
        return {"errors": 1}


def _summarize_failures(
    stats: dict[str, int], deletion_stats: dict[str, int], recovery_stats: dict[str, int],
) -> str:
    """処理できなかった件数をまとめる。失敗が無ければ空文字"""
    counts = {
        "48h経過チェックの失敗": stats.get("errors", 0),
        "通知先が無く通知できなかった期限超過": stats.get("expired_unnotified", 0),
        "削除チェックの失敗": deletion_stats.get("errors", 0),
        "未通知の違反の回収の失敗": recovery_stats.get("errors", 0),
    }
    return " / ".join(f"{label}: {count}件" for label, count in counts.items() if count)


def lambda_handler(event: dict, context: Any) -> dict:
    ctx = build_context(event, context, service=SERVICE)
    total_timer = Timer()
    log_info(ctx, action="request_received")

    try:
        cfg = load_config()

        workspace_clients = _build_workspace_clients()

        notion = NotionClient(cfg.notion_api_key, cfg.notion_db_id)

        stats = _run_stage(ctx, "process_reminders", lambda: process_reminders(
            notion=notion,
            hours_threshold=cfg.hours_threshold,
            slack_clients=workspace_clients,
            notion_api_key=cfg.notion_api_key,
            template_db_id=cfg.template_db_id,
        ))

        deletion_stats = _run_stage(ctx, "process_deletion_check", lambda: process_deletion_check(
            notion=notion,
            slack_clients=workspace_clients,
        ))

        recovery_stats = _run_stage(ctx, "recover_unnotified", lambda: process_unnotified(
            notion=notion,
            slack_clients=workspace_clients,
            notion_api_key=cfg.notion_api_key,
            template_db_id=cfg.template_db_id,
        ))

        elapsed_ms = total_timer.ms()
        log_info(ctx, action="completed", stats=stats,
                 deletion_stats=deletion_stats,
                 recovery_stats=recovery_stats,
                 elapsed_ms=round(elapsed_ms, 1))
        emit_metric(ctx, "TotalLatencyMs", elapsed_ms, unit="Milliseconds")

        # レコード単位・段単位の失敗は握って続けているので、件数でヘルスを判定する
        failure_summary = _summarize_failures(stats, deletion_stats, recovery_stats)
        if failure_summary:
            emit_metric(ctx, "RemindError", 1)
            write_health(SERVICE, "エラー", failure_summary, notion_api_key=cfg.notion_api_key)
        else:
            write_health(SERVICE, "正常", notion_api_key=cfg.notion_api_key)
        return {"statusCode": 200, "body": "ok"}

    except Exception as e:
        log_error(ctx, action="handler_failed", error=e)
        emit_metric(ctx, "RemindError", 1)
        write_health(SERVICE, "エラー", str(e))
        return {"statusCode": 200, "body": "error_handled"}
