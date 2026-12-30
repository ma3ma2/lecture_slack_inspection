from __future__ import annotations

from typing import Any, Callable

from common.notion_client import NotionClient
from common.observability import emit_metric, log, log_error, log_info

from ..components.slack_identity import resolve_slack_identity
from ..components.slack_notifier import (
    send_edit_close_failed_reply,
    send_edit_closed_reply,
    send_edit_still_violation_reply,
    send_new_violation_alert,
    send_reopen_failed_reply,
)
from .models import InspectEvent, ModerationResult, severity_rank
from .violation_transition import decide_edit_transition


def _extract_rich_text_prop(page: dict[str, Any], prop_name: str) -> str:
    props = page.get("properties") or {}
    rich_text = (props.get(prop_name) or {}).get("rich_text") or []
    if not rich_text:
        return ""

    first = rich_text[0]
    if not isinstance(first, dict):
        return ""

    plain_text = first.get("plain_text")
    if isinstance(plain_text, str):
        return plain_text

    text_obj = first.get("text") or {}
    content = text_obj.get("content")
    if isinstance(content, str):
        return content

    return ""


def _extract_url_prop(page: dict[str, Any], prop_name: str) -> str | None:
    props = page.get("properties") or {}
    url = (props.get(prop_name) or {}).get("url")
    return url if isinstance(url, str) and url else None


def _extract_admin_thread_info(notion: NotionClient, existing_page: dict[str, Any]) -> tuple[str, str]:
    try:
        fields = notion.extract_reminder_fields(existing_page)
        if isinstance(fields, dict):
            admin_channel_id = fields.get("admin_channel_id")
            admin_message_ts = fields.get("admin_message_ts")
            if isinstance(admin_channel_id, str) and isinstance(admin_message_ts, str):
                if admin_channel_id and admin_message_ts:
                    return admin_channel_id, admin_message_ts
    except Exception:
        pass

    admin_channel_id = _extract_rich_text_prop(existing_page, "通知チャンネルID")
    admin_message_ts = _extract_rich_text_prop(existing_page, "通知メッセージTS")
    return admin_channel_id, admin_message_ts


def _resolve_article_display_name(
    notion: NotionClient,
    notion_page_id: str | None,
    article_id: str | None,
) -> str | None:
    if not article_id:
        return None

    article_display_name = article_id
    article_page_id = notion.find_article_page_id(article_id)
    if article_page_id:
        if notion_page_id:
            notion.set_article_relation(notion_page_id, article_page_id)
        resolved_name = notion.get_article_name(article_page_id)
        if isinstance(resolved_name, str) and resolved_name.strip():
            article_display_name = resolved_name.strip()

    return article_display_name


def _get_post_link(context: Any, slack_client: Any, inspect_event: InspectEvent) -> str:
    """投稿のリンクを取得する。取得できなければ、チャンネル ID と ts から組み立てる。

    定期処理はリンクから投稿の場所を読むため、取得の失敗で記録や通知を止めず、空にもしない。
    """
    try:
        link = slack_client.chat_getPermalink(
            channel=inspect_event.channel_id,
            message_ts=inspect_event.message_ts,
        ).get("permalink")
        if link:
            return link
    except Exception as e:
        log_error(context, action="fetch_permalink", error=e)

    link = (
        f"https://slack.com/archives/{inspect_event.channel_id}"
        f"/p{inspect_event.message_ts.replace('.', '')}"
    )
    if inspect_event.thread_ts and inspect_event.thread_ts != inspect_event.message_ts:
        link += f"?thread_ts={inspect_event.thread_ts}&cid={inspect_event.channel_id}"
    return link


# API の例外の文言は入力 (投稿本文やプロンプト) の抜粋を含むことがあるため、先頭だけをログに残す
_MAX_LOGGED_ERROR_CHARS = 200

_REOPEN_FAILED = "未対応への再オープンに失敗"


def _record_if_undetermined(
    context: Any, cfg: Any, inspect_event: InspectEvent, result: ModerationResult,
) -> bool:
    """判定できなかった投稿をログとメトリクスに残す。残したら True。

    フラグが無効なら何もせず False を返し、従来どおり「違反なし」として進む。
    人が判定し直せるように投稿の場所は残すが、本文は残さない。
    """
    if getattr(cfg, "record_detection_failure", False) is not True or not result.error:
        return False

    log(
        "ERROR", context, action="judge", result="undetermined",
        event_kind=inspect_event.kind,
        channel_id=inspect_event.channel_id,
        message_ts=inspect_event.message_ts,
        error_message=result.error[:_MAX_LOGGED_ERROR_CHARS],
    )
    emit_metric(context, "DetectionFailure", 1)
    return True


def _create_violation_record_and_alert(
    *,
    context: Any,
    cfg: Any,
    inspect_event: InspectEvent,
    slack_client: Any,
    notion: NotionClient,
    result: ModerationResult,
    failures: list[str],
    reopen_page_id: str | None = None,
    reopened_from: str | None = None,
) -> dict:
    """違反を記録してアラートを送る。

    reopen_page_id を渡すと、新しい記録を作らず、終了済みのその記録を 未対応 に戻す。
    同じ投稿の記録を 2 件にすると、以後の編集がどちらを指すか決まらないため。
    """
    identity = resolve_slack_identity(
        context=context,
        slack_client=slack_client,
        raw_user_id=inspect_event.user_id,
        raw_channel_id=inspect_event.channel_id,
        raw_team_id=inspect_event.team_id,
    )

    if not reopen_page_id and notion.check_duplicate_violation(inspect_event.message_ts):
        log_info(context, action="duplicate_skip", message_ts=inspect_event.message_ts)
        return {"statusCode": 200, "body": "duplicate"}

    post_link = _get_post_link(context, slack_client, inspect_event)

    judgement = {
        "post_content": inspect_event.text,
        "method": getattr(result, "method", None) or "LLM",
        "reason": result.rationale,
        "severity": result.severity,
        "categories": result.categories,
        "confidence": result.confidence,
    }
    if reopen_page_id:
        notion_page_id = (
            reopen_page_id if notion.reopen_violation(reopen_page_id, **judgement) else None
        )
    else:
        notion_page_id = notion.create_violation_log(
            **judgement,
            user_id=identity.profile_name,
            channel=identity.channel_name,
            workspace=identity.workspace_name,
            result="Violation",
            post_link=post_link,
            article_id=result.article_id,
            message_ts=inspect_event.message_ts,
            team_id=inspect_event.team_id,
        )
    if not notion_page_id:
        # 記録が無いと、ボタンを押しても状態を追えない。通知は送らず、失敗として残す
        log(
            "ERROR", context, result="fail",
            action="notion_page_reopened" if reopen_page_id else "notion_page_created",
            channel_id=inspect_event.channel_id, message_ts=inspect_event.message_ts,
        )
        emit_metric(context, "ViolationRecordFailure", 1)
        failures.append(_REOPEN_FAILED if reopen_page_id else "違反ログの作成に失敗")
        return {"statusCode": 200, "body": "error_handled"}
    log_info(
        context, page_id=notion_page_id,
        action="notion_page_reopened" if reopen_page_id else "notion_page_created",
    )

    article_display_name = _resolve_article_display_name(
        notion=notion,
        notion_page_id=notion_page_id,
        article_id=result.article_id,
    )

    alert_resp = send_new_violation_alert(
        context=context,
        slack_client=slack_client,
        cfg=cfg,
        trace_id=context.trace_id,
        identity=identity,
        raw_user_id=inspect_event.user_id,
        raw_channel_id=inspect_event.channel_id,
        message_ts=inspect_event.message_ts,
        post_text=inspect_event.text,
        post_link=post_link,
        notion_page_id=notion_page_id,
        article_display_name=article_display_name,
        result=result,
        reopened_from=reopened_from,
    )

    destination = {
        "admin_channel_id": cfg.alert_private_channel_id,
        "admin_message_ts": alert_resp["ts"],
    }
    # 通知先が残らないと、定期処理が未通知とみなして送り直すため、1 回だけやり直す
    if not (
        notion.update_admin_notification(notion_page_id, **destination)
        or notion.update_admin_notification(notion_page_id, **destination)
    ):
        log("ERROR", context, action="save_admin_notification", result="fail", page_id=notion_page_id)
        failures.append("通知先の保存に失敗")
        return {"statusCode": 200, "body": "error_handled"}

    log_info(context, action="alert_sent", result="success", page_id=notion_page_id)
    return {"statusCode": 200, "body": "ok"}


def handle_new_message(
    *,
    context: Any,
    cfg: Any,
    inspect_event: InspectEvent,
    slack_client: Any,
    notion: NotionClient,
    moderate_text: Callable[[str], ModerationResult],
    failures: list[str] | None = None,
) -> dict:
    """failures を渡すと、握って 200 を返した失敗の種類を追加する（ヘルスの判定に使う）"""
    failures = failures if failures is not None else []
    result = moderate_text(inspect_event.text)
    if isinstance(result.error, str) and result.error:
        failures.append("判定不能")

    if _record_if_undetermined(context, cfg, inspect_event, result):
        return {"statusCode": 200, "body": "ok"}

    if not result.is_violation or severity_rank(result.severity) < severity_rank(cfg.min_severity_to_alert):
        log_info(context, action="judge", result="not_violation")
        return {"statusCode": 200, "body": "ok"}

    try:
        return _create_violation_record_and_alert(
            context=context,
            cfg=cfg,
            inspect_event=inspect_event,
            slack_client=slack_client,
            notion=notion,
            result=result,
            failures=failures,
        )
    except Exception as e:
        log_error(context, action="external_service_call", error=e)
        failures.append(f"記録・通知の処理に失敗: {type(e).__name__}")
        return {"statusCode": 200, "body": "error_handled"}


def handle_edited_message(
    *,
    context: Any,
    cfg: Any,
    inspect_event: InspectEvent,
    slack_client: Any,
    notion: NotionClient,
    moderate_text: Callable[[str], ModerationResult],
    failures: list[str] | None = None,
) -> dict:
    """failures を渡すと、握って 200 を返した失敗の種類を追加する（ヘルスの判定に使う）"""
    failures = failures if failures is not None else []
    result = moderate_text(inspect_event.text)
    if isinstance(result.error, str) and result.error:
        failures.append("判定不能")

    # 判定できていないのに「修正された」とみなして、対応中の違反を閉じないようにする。
    # 記録するかどうかはフラグに従うが、閉じないことはフラグに関係なく守る
    if isinstance(result.error, str) and result.error:
        if not _record_if_undetermined(context, cfg, inspect_event, result):
            log_info(context, action="edit_judge", result="skipped_undetermined")
        return {"statusCode": 200, "body": "ok"}

    existing_page = notion.find_violation_by_message_ts(inspect_event.message_ts)

    decision = decide_edit_transition(
        existing_page=existing_page,
        result=result,
        min_severity_to_alert=cfg.min_severity_to_alert,
    )

    if decision.action == "no_action":
        log_info(
            context,
            action="edit_judge",
            result="no_action",
            status=decision.current_status,
        )
        return {"statusCode": 200, "body": "ok"}

    if decision.action == "create_new_violation":
        try:
            return _create_violation_record_and_alert(
                context=context,
                cfg=cfg,
                inspect_event=inspect_event,
                slack_client=slack_client,
                notion=notion,
                result=result,
                failures=failures,
            )
        except Exception as e:
            log_error(context, action="external_service_call", error=e)
            failures.append(f"記録・通知の処理に失敗: {type(e).__name__}")
            return {"statusCode": 200, "body": "error_handled"}

    assert existing_page is not None

    admin_channel_id, admin_message_ts = _extract_admin_thread_info(notion, existing_page)
    saved_post_link = _extract_url_prop(existing_page, "投稿リンク")

    if decision.action == "reopen_violation":
        try:
            response = _create_violation_record_and_alert(
                context=context,
                cfg=cfg,
                inspect_event=inspect_event,
                slack_client=slack_client,
                notion=notion,
                result=result,
                failures=failures,
                reopen_page_id=existing_page["id"],
                reopened_from=decision.current_status,
            )
        except Exception as e:
            # 未対応 に戻したあとの通知の失敗は、定期処理が送り直す
            log_error(context, action="external_service_call", error=e)
            failures.append(f"記録・通知の処理に失敗: {type(e).__name__}")
            return {"statusCode": 200, "body": "error_handled"}
        if _REOPEN_FAILED in failures and admin_channel_id and admin_message_ts:
            # 編集イベントは再送されず、記録も終了済みのままなので、人に知らせる
            send_reopen_failed_reply(
                slack_client=slack_client,
                admin_channel_id=admin_channel_id,
                admin_message_ts=admin_message_ts,
                current_status=decision.current_status or "",
                post_link=saved_post_link,
            )
        return response

    if decision.action == "reply_still_violation":
        if admin_channel_id and admin_message_ts:
            send_edit_still_violation_reply(
                slack_client=slack_client,
                admin_channel_id=admin_channel_id,
                admin_message_ts=admin_message_ts,
                previous_text=inspect_event.previous_text or "",
                current_text=inspect_event.text,
                post_link=saved_post_link,
            )
        log_info(
            context,
            action="edit_judge",
            result="still_violation",
            status=decision.current_status,
        )
        return {"statusCode": 200, "body": "ok"}

    if decision.action == "close_by_edit":
        page_id = existing_page.get("id")
        closed = isinstance(page_id, str) and page_id and notion.mark_closed_by_edit(page_id)
        if not closed:
            log(
                "ERROR", context, action="edit_judge", result="close_failed",
                page_id=page_id, status=decision.current_status,
            )
            failures.append("対応終了への更新に失敗")
            # 編集イベントは再送されず、自動では閉じ直せないので、人に知らせる
            if admin_channel_id and admin_message_ts:
                send_edit_close_failed_reply(
                    slack_client=slack_client,
                    admin_channel_id=admin_channel_id,
                    admin_message_ts=admin_message_ts,
                    post_link=saved_post_link,
                )
            return {"statusCode": 200, "body": "error_handled"}

        if admin_channel_id and admin_message_ts:
            send_edit_closed_reply(
                slack_client=slack_client,
                admin_channel_id=admin_channel_id,
                admin_message_ts=admin_message_ts,
                previous_text=inspect_event.previous_text or "",
                current_text=inspect_event.text,
                post_link=saved_post_link,
            )
        log_info(
            context,
            action="edit_judge",
            result="closed_by_edit",
            status=decision.current_status,
        )
        return {"statusCode": 200, "body": "ok"}

    return {"statusCode": 200, "body": "ok"}