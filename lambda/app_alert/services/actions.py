import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, TYPE_CHECKING

if TYPE_CHECKING:
    from slack_sdk import WebClient
    from common.notion_client import NotionClient

from common.template_manager import (
    DEFAULT_TEMPLATE_OPTION_VALUE,
    render_template,
    resolve_template,
)

logger = logging.getLogger(__name__)

RETRY_RECORD_ACTION_ID = "retry_record"
STATUS_BLOCK_ID = "admin_status"


@dataclass(frozen=True)
class Transition:
    """ボタンごとに許可する状態の遷移"""
    allowed_from: frozenset[str]
    target: str
    emoji: str
    sent_name: str = ""  # 元投稿に送るものの呼び名。空なら送信を伴わない


# 48h 通知はステータス更新より先に送るため、そのボタンは 警告済み のうちに押されうる
_TRANSITIONS: dict[str, Transition] = {
    "approve_violation": Transition(frozenset({"未対応"}), "警告済み", "✅", "警告"),
    "dismiss_violation": Transition(frozenset({"未対応"}), "対応不要", "🚫"),
    "rewarn_violation": Transition(frozenset({"警告済み", "期限超過"}), "再警告済み", "🔔", "再警告"),
    "close_violation": Transition(
        frozenset({"警告済み", "期限超過", "再警告済み"}), "対応終了", "📋",
    ),
}

# 送信済みで記録に失敗したもの（page_id, action_id）→ 再試行に使う記録内容。
# 通知の書き換えにも失敗すると元のボタンが残る。同じ実行環境で押し直されたときに
# 再送せず、記録だけをやり直すための補助（実行環境が変わると失われる）
_sent_unrecorded: dict[tuple[str, str], dict[str, Any]] = {}


@dataclass(frozen=True)
class ActionContext:
    action_id: str
    value: dict[str, Any]
    admin_channel: str | None
    admin_message_ts: str | None
    admin_blocks: list[dict[str, Any]] | None
    selected_template_page_id: str | None
    # 通知がスレッド返信（48h 通知）なら親の ts。失敗の知らせを同じスレッドに出すために使う
    admin_thread_ts: str | None = None


def _extract_template_selection(payload: dict) -> str | None:
    """block_actionsペイロードのstateからプルダウン選択値を取得（全block走査）

    既定 option（DEFAULT_TEMPLATE_OPTION_VALUE）は page_id ではないため、未選択として None を返す。
    """
    state = payload.get("state", {}).get("values", {})
    for block_data in state.values():
        for action_data in block_data.values():
            selected = action_data.get("selected_option")
            if selected:
                value = selected.get("value")
                return None if value == DEFAULT_TEMPLATE_OPTION_VALUE else value
    return None


def parse_action_context(payload: dict) -> ActionContext | None:
    payload_type = payload.get("type")
    if payload_type is not None and payload_type != "block_actions":
        return None

    actions = payload.get("actions") or []
    if not actions:
        return None
    action = actions[0]
    action_id = action.get("action_id") or ""
    raw_value = action.get("value") or "{}"
    try:
        value = json.loads(raw_value) if isinstance(raw_value, str) else dict(raw_value)
    except Exception:
        value = {}

    container = payload.get("container") or {}

    msg = payload.get("message") or {}
    admin_blocks = msg.get("blocks") if isinstance(msg.get("blocks"), list) else None

    return ActionContext(
        action_id=action_id,
        value=value,
        admin_channel=container.get("channel_id"),
        admin_message_ts=container.get("message_ts"),
        admin_blocks=admin_blocks,
        selected_template_page_id=_extract_template_selection(payload),
        admin_thread_ts=container.get("thread_ts") or msg.get("thread_ts"),
    )


def _now_slack_datetime_token() -> str:
    now = datetime.now(timezone.utc)
    unix_sec = int(now.timestamp())
    fallback = now.strftime("%Y-%m-%d %H:%M")
    return f"<!date^{unix_sec}^{{date_short_pretty}} {{time}}|{fallback}>"


def _remaining_actions(
    original_blocks: list[dict[str, Any]] | None, status: str,
) -> list[dict[str, Any]]:
    """元メッセージの actions のうち、status からまだ押せるボタンだけを残したもの"""
    remaining: list[dict[str, Any]] = []
    for b in (original_blocks or []):
        if b.get("type") != "actions":
            continue
        usable = [
            e for e in b.get("elements") or []
            if (t := _TRANSITIONS.get(e.get("action_id") or "")) and status in t.allowed_from
        ]
        if usable:
            remaining.append({**b, "elements": usable})
    return remaining


def _build_admin_updated_blocks(
    original_blocks: list[dict[str, Any]] | None,
    status_text: str,
) -> list[dict[str, Any]]:
    """元メッセージからボタン・プルダウンを除去し、ステータスを先頭に挿入。

    残すボタンは _remaining_actions で作り、呼び出し側が末尾に付ける。
    """
    status_block = {
        "type": "context",
        "block_id": STATUS_BLOCK_ID,
        "elements": [{"type": "mrkdwn", "text": status_text}],
    }

    new_blocks: list[dict[str, Any]] = [status_block]

    for b in (original_blocks or []):
        # 前回のステータス表示は残さない（記録の再試行で書き換えるとき）
        if b.get("type") == "actions" or b.get("block_id") == STATUS_BLOCK_ID:
            continue
        # プルダウン付きsectionを除去（warning_template / rewarn_template）
        if b.get("type") == "section" and b.get("accessory", {}).get("type") == "static_select":
            continue
        new_blocks.append(b)

    return new_blocks


def _responder_text(responder_id: str | None) -> str:
    return f"<@{responder_id}>" if responder_id else "（不明）"


def _post_admin_notice(
    slack: "WebClient",
    context: ActionContext,
    text: str,
    blocks: list[dict[str, Any]] | None = None,
) -> bool:
    """管理chの通知のスレッドに知らせを出す。失敗しても例外は投げない"""
    thread_ts = context.admin_thread_ts or context.admin_message_ts
    if not context.admin_channel or not thread_ts:
        logger.error("No admin thread to post notice")
        return False
    try:
        slack.chat_postMessage(
            channel=context.admin_channel,
            thread_ts=thread_ts,
            text=text,
            **({"blocks": blocks} if blocks else {}),
        )
        return True
    except Exception as e:
        logger.error("Failed to post admin notice: %s", e)
        return False


def _update_admin_message(
    slack: "WebClient",
    context: ActionContext,
    text: str,
    status_text: str,
    status: str,
    extra_blocks: list[dict[str, Any]] | None = None,
) -> bool:
    """管理chのメッセージをステータス表示に更新する。ボタンは status から押せるものだけを残す。

    更新できなければ、同じ内容をスレッドに出して False を返す。
    """
    if not context.admin_channel or not context.admin_message_ts:
        return True
    extra = (extra_blocks or []) + _remaining_actions(context.admin_blocks, status)
    try:
        slack.chat_update(
            channel=context.admin_channel,
            ts=context.admin_message_ts,
            text=text,
            blocks=_build_admin_updated_blocks(context.admin_blocks, status_text) + extra,
        )
        return True
    except Exception as e:
        logger.error("Failed to update admin message: %s", e)

    notice = f"{status_text}\n元の通知の表示は更新できませんでした。元の通知のボタンは押さないでください。"
    _post_admin_notice(
        slack, context, notice,
        blocks=[{"type": "section", "text": {"type": "mrkdwn", "text": notice}}, *extra],
    )
    return False


def _show_done(
    slack: "WebClient", context: ActionContext, transition: Transition, responder_id: str | None,
) -> bool:
    status_text = (
        f"{transition.emoji} *{transition.target}* by {_responder_text(responder_id)}"
        f" • {_now_slack_datetime_token()}"
    )
    return _update_admin_message(slack, context, transition.target, status_text, transition.target)


def _check_transition(
    slack: "WebClient",
    notion: "NotionClient",
    context: ActionContext,
    page_id: str | None,
    allowed: frozenset[str],
) -> bool | None:
    """現在のステータスを読み、処理してよいかを返す。

    None なら処理してよい。True / False なら処理せず、その値をハンドラの戻り値にする。
    """
    if not page_id:
        logger.error("Missing notion_page_id for %s", context.action_id)
        _post_admin_notice(
            slack, context,
            "⚠️ この通知には Notion の記録がひも付いていないため、処理しませんでした。手動で対応してください。",
        )
        return False

    status = notion.get_status(page_id)
    if status is None:
        _post_admin_notice(
            slack, context,
            "⚠️ Notion の現在のステータスを確認できなかったため、処理しませんでした。"
            "時間をおいてもう一度押してください。",
        )
        return False

    if status not in allowed:
        logger.info("Skip %s: current status is %s", context.action_id, status or "(empty)")
        label = f"処理済み（現在のステータス: {status or '未設定'}）"
        return _update_admin_message(slack, context, label, f"ℹ️ *{label}*", status)

    return None


def _record_sent(notion: "NotionClient", record: dict[str, Any]) -> bool:
    """送信した事実を Notion に記録する。同じ内容で何度呼んでもよい"""
    page_id = record["notion_page_id"]
    sent_at = datetime.fromisoformat(record["sent_at"])
    responder = record.get("responder") or ""
    template_page_id = record.get("template_page_id") or ""

    if record["op"] == "rewarn_violation":
        return bool(notion.update_rewarn_info(
            page_id,
            rewarn_sent_at=sent_at,
            template_page_id=template_page_id,
            responder_name=responder,
        ))

    if not notion.update_status(
        page_id, _TRANSITIONS[record["op"]].target,
        warning_sent_at=sent_at,
        responder_id=responder or None,
    ):
        return False
    if template_page_id:
        return bool(notion.set_template_relation(page_id, template_page_id))
    return True


def _record_and_show(
    slack: "WebClient",
    notion: "NotionClient",
    context: ActionContext,
    record: dict[str, Any],
    responder_id: str | None,
) -> bool:
    """記録して管理chに結果を出す。記録に失敗したら、記録だけをやり直すボタンに差し替える"""
    transition = _TRANSITIONS[record["op"]]
    key = (record["notion_page_id"], record["op"])

    if _record_sent(notion, record):
        _sent_unrecorded.pop(key, None)
        logger.info("Updated Notion %s to %s", record["notion_page_id"], transition.target)
        return _show_done(slack, context, transition, responder_id)

    _sent_unrecorded[key] = record
    label = f"{transition.sent_name}は送信済み・Notion の記録に失敗"
    status_text = (
        f"⚠️ *{label}* by {_responder_text(responder_id)} • {_now_slack_datetime_token()}\n"
        "「記録を再試行」は Notion の更新だけを行い、投稿者には再送しません。"
    )
    retry_block = {
        "type": "actions",
        "elements": [{
            "type": "button",
            "text": {"type": "plain_text", "text": "記録を再試行"},
            "action_id": RETRY_RECORD_ACTION_ID,
            "value": json.dumps(record, ensure_ascii=False, separators=(",", ":")),
        }],
    }
    # Notion はまだ前の状態だが、送信は済んでいるので、送信後の状態として残すボタンを決める
    _update_admin_message(slack, context, label, status_text, transition.target, [retry_block])
    return False


def _send_and_record(
    context: ActionContext,
    slack: "WebClient",
    notion: "NotionClient",
    op: str,
    usage: str,
    responder_id: str | None,
    responder_name: str | None,
    notion_api_key: str,
    notion_template_db_id: str,
) -> bool:
    """元投稿のスレッドに警告・再警告を送り、Notion に記録する"""
    origin_channel = context.value.get("origin_channel")
    origin_ts = context.value.get("origin_ts")
    page_id = context.value.get("notion_page_id")
    transition = _TRANSITIONS[op]

    if not origin_channel or not origin_ts:
        logger.error("Missing origin info for %s", op)
        _post_admin_notice(
            slack, context, "⚠️ 元投稿の情報が無いため送信できませんでした。手動で対応してください。",
        )
        return False

    blocked = _check_transition(slack, notion, context, page_id, transition.allowed_from)
    if blocked is not None:
        return blocked

    pending = _sent_unrecorded.get((page_id, op))
    if pending:
        logger.info("Already sent, retry recording only: %s", page_id)
        return _record_and_show(slack, notion, context, pending, responder_id)

    try:
        template_body = resolve_template(
            usage,
            api_key=notion_api_key,
            db_id=notion_template_db_id,
            template_page_id=context.selected_template_page_id or "",
        )
        text = render_template(template_body, article=context.value.get("article_id") or "")
        slack.chat_postMessage(channel=origin_channel, thread_ts=origin_ts, text=text)
    except Exception as e:
        logger.error("Failed to send for %s: %s", op, e)
        # タイムアウトでは届いている場合もあるため、確認を促す
        _post_admin_notice(
            slack, context,
            f"⚠️ {transition.sent_name}の送信に失敗しました。元投稿のスレッドに"
            "届いていないことを確認してから、もう一度押してください。",
        )
        return False
    logger.info("Posted %s to %s/%s", op, origin_channel, origin_ts)

    record = {
        "op": op,
        "notion_page_id": page_id,
        "sent_at": datetime.now(timezone.utc).isoformat(),
        "responder": responder_name or responder_id or "",
        "template_page_id": context.selected_template_page_id or "",
    }
    return _record_and_show(slack, notion, context, record, responder_id)


def _update_only(
    context: ActionContext,
    slack: "WebClient",
    notion: "NotionClient",
    op: str,
    responder_id: str | None,
    update: Callable[[str], bool],
) -> bool:
    """送信を伴わない操作。失敗したらボタンを残し、押し直しでやり直せるようにする"""
    page_id = context.value.get("notion_page_id")
    transition = _TRANSITIONS[op]

    blocked = _check_transition(slack, notion, context, page_id, transition.allowed_from)
    if blocked is not None:
        return blocked

    if not update(page_id):
        _post_admin_notice(
            slack, context,
            f"⚠️ Notion を「{transition.target}」に更新できませんでした。"
            "時間をおいてもう一度押してください。",
        )
        return False
    logger.info("Updated Notion %s to %s", page_id, transition.target)
    return _show_done(slack, context, transition, responder_id)


def handle_approve_violation(
    context: ActionContext,
    slack: "WebClient",
    notion: "NotionClient",
    responder_id: str | None = None,
    responder_name: str | None = None,
    notion_api_key: str = "",
    notion_template_db_id: str = "",
) -> bool:
    """警告ボタン押下時の処理: 違反投稿に警告送信 + Notion更新"""
    return _send_and_record(
        context, slack, notion, "approve_violation", "警告",
        responder_id, responder_name, notion_api_key, notion_template_db_id,
    )


def handle_dismiss_violation(
    context: ActionContext,
    slack: "WebClient",
    notion: "NotionClient",
    responder_id: str | None = None,
    responder_name: str | None = None,
) -> bool:
    """対応不要ボタン押下時の処理: Notionステータスを対応不要に更新"""
    return _update_only(
        context, slack, notion, "dismiss_violation", responder_id,
        lambda page_id: notion.update_status(
            page_id, "対応不要", responder_id=responder_name or responder_id,
        ),
    )


def handle_rewarn_violation(
    context: ActionContext,
    slack: "WebClient",
    notion: "NotionClient",
    responder_id: str | None = None,
    responder_name: str | None = None,
    notion_api_key: str = "",
    notion_template_db_id: str = "",
) -> bool:
    """再警告ボタン押下時の処理: 違反投稿に再警告送信 + Notion更新"""
    return _send_and_record(
        context, slack, notion, "rewarn_violation", "再警告",
        responder_id, responder_name, notion_api_key, notion_template_db_id,
    )


def handle_close_violation(
    context: ActionContext,
    slack: "WebClient",
    notion: "NotionClient",
    responder_id: str | None = None,
    responder_name: str | None = None,
) -> bool:
    """対応終了ボタン押下時の処理: Notionステータスを対応終了に更新"""
    return _update_only(
        context, slack, notion, "close_violation", responder_id,
        lambda page_id: notion.mark_closed(
            page_id, responder_name=responder_name or responder_id or "",
        ),
    )


def handle_retry_record(
    context: ActionContext,
    slack: "WebClient",
    notion: "NotionClient",
    responder_id: str | None = None,
) -> bool:
    """「記録を再試行」押下時の処理: Notion の更新だけをやり直す。投稿者には何も送らない"""
    record = context.value
    transition = _TRANSITIONS.get(record.get("op") or "")
    if transition is None or not transition.sent_name or not record.get("sent_at"):
        logger.error("Invalid retry_record value")
        return False

    # ステータスだけ更新できてテンプレートの記録に失敗した場合もあるため、更新後の状態も許す
    blocked = _check_transition(
        slack, notion, context, record.get("notion_page_id"),
        transition.allowed_from | {transition.target},
    )
    if blocked is not None:
        return blocked
    return _record_and_show(slack, notion, context, record, responder_id)
