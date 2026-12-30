"""リマインドサービス: Notionポーリングで 48h経過通知 + 削除検知"""

import logging
import os
from enum import Enum
from typing import Any, Callable, Optional

from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError

from common.notion_client import NotionClient
from common.secret_manager import get_parameter_by_name
from common.slack_utils import encode_alert_button_value
from common.template_manager import (
    resolve_template, render_template, compose_message, get_template_options,
)
from common.violation_alert_ui import build_violation_alert_blocks
from app_remind.components.slack_ui import build_48h_alert_blocks

logger = logging.getLogger(__name__)

TITLE_TRUNCATE_LEN = 50

# 未通知の違反の回収。作成直後は Lambda A（上限 30 秒）が通知を送る前かもしれないので待つ
UNNOTIFIED_MIN_AGE_MINUTES = 3
UNNOTIFIED_MAX_AGE_HOURS = 24
MAX_RECOVERIES_PER_RUN = 10


class MessageState(Enum):
    """元投稿の存在確認の結果"""

    EXISTS = "exists"
    DELETED = "deleted"
    UNKNOWN = "unknown"  # API エラーなどで確認できなかった。削除とはみなさない


def check_message_exists(
    slack: WebClient, channel_id: str, message_ts: str, thread_ts: Optional[str] = None,
) -> MessageState:
    """元投稿がまだ存在するか確認する（tombstone=削除済みも検出）

    API が成功し、対象が無いか tombstone のときだけ DELETED とする。
    thread_ts があり message_ts と異なればスレッド返信とみなす。返信は
    conversations.history に出ないため conversations.replies で確認する。
    """
    is_reply = bool(thread_ts) and thread_ts != message_ts
    try:
        if is_reply:
            # 親は範囲外でも先頭に含まれるため、limit=1 にすると返信が落ちる
            resp = slack.conversations_replies(
                channel=channel_id,
                ts=thread_ts,
                oldest=message_ts,
                latest=message_ts,
                inclusive=True,
                limit=10,
            )
        else:
            resp = slack.conversations_history(
                channel=channel_id,
                oldest=message_ts,
                latest=message_ts,
                inclusive=True,
                limit=1,
            )
    except Exception as e:  # タイムアウトなど SlackApiError 以外も、削除とみなさない
        logger.error("Message existence check failed (%s/%s): %s", channel_id, message_ts, e)
        return MessageState.UNKNOWN

    message = next(
        (m for m in resp.get("messages") or [] if m.get("ts") == message_ts), None,
    )
    if message is None:
        if is_reply and resp.get("has_more"):
            # 続きのページに残っている可能性があるので、削除と断定しない
            logger.error("Reply not found in first page (%s/%s)", channel_id, message_ts)
            return MessageState.UNKNOWN
        return MessageState.DELETED
    # スレッド返信があると削除後もtombstoneとして残る
    if message.get("subtype") == "tombstone":
        return MessageState.DELETED
    return MessageState.EXISTS


def _send_thread_message(slack: WebClient, channel_id: str, message_ts: str, text: str, log_prefix: str) -> bool:
    """スレッド返信でメッセージを送信"""
    try:
        slack.chat_postMessage(
            channel=channel_id,
            thread_ts=message_ts,
            text=text,
        )
        return True
    except SlackApiError as e:
        logger.error("Failed to send %s (%s/%s): %s", log_prefix, channel_id, message_ts, e)
        return False


def _installation_param(team_id: str, name: str) -> str:
    prefix = os.getenv("SLACK_INSTALLATION_PARAM_PREFIX", "/slack/installation").rstrip("/")
    return get_parameter_by_name(f"{prefix}/{team_id}/{name}")


def _resolve_slack_client(
    workspace: Optional[str],
    slack_clients: dict[str, WebClient],
    team_id: Optional[str] = None,
) -> Optional[WebClient]:
    """ワークスペース名またはteam_idからSlackクライアントを解決する

    優先順位:
    1. team_id → OAuthで保存されたper-teamトークン (SSM)
    2. workspace名 → 環境変数で設定されたワークスペース別トークン

    どちらも解決できなければ None を返す (呼び出し側で skip 判定する)。
    """
    if team_id:
        token = _installation_param(team_id, "bot_token")
        if token:
            return WebClient(token=token)

    if workspace and workspace in slack_clients:
        return slack_clients[workspace]

    logger.warning("[SKIP] No Slack client resolvable (team_id=%s workspace=%s)", team_id, workspace)
    return None


def _build_message(usage: str, fields: dict, notion_api_key: str = "", template_db_id: str = "") -> str:
    """用途に応じたメッセージを組み立てる

    優先順位:
    1. Relation指定（template_page_id）→ そのテンプレート
    2. テンプレートDB → 用途に一致するもの
    3. フォールバック
    """
    template_body = resolve_template(
        usage,
        api_key=notion_api_key,
        db_id=template_db_id,
        template_page_id=fields.get("template_page_id", ""),
    )
    rendered = render_template(
        template_body,
        article=fields.get("article_name") or "",
        post_link=fields.get("post_link") or "",
        poster=fields.get("poster") or "",
    )
    return compose_message(rendered)


def _template_options(usage: str, notion_api_key: str, template_db_id: str) -> Optional[list[tuple[str, str]]]:
    """プルダウンに出すテンプレートの選択肢。取得できなければ None（既定の文面になる）"""
    if not notion_api_key or not template_db_id:
        return None
    try:
        raw = get_template_options(notion_api_key, template_db_id)
        return [(o["name"], o["page_id"]) for o in raw if o.get("usage") == usage]
    except Exception as e:
        logger.error("Failed to fetch %s template options: %s", usage, e)
        return None


def _send_48h_notification(
    slack: WebClient,
    notion: NotionClient,
    fields: dict,
    page_id: str,
    notion_api_key: str = "",
    template_db_id: str = "",
) -> Optional[str]:
    """管理chに48h経過通知（ボタン付き）を送信する。

    初回通知があればスレッド返信、無ければ新しい投稿にする。
    送れたら通知の ts、送れなければ None を返す。
    """
    admin_channel = fields["admin_channel_id"]
    admin_ts = fields["admin_message_ts"]

    # 再警告テンプレートの選択肢を取得
    rewarn_options = _template_options("再警告", notion_api_key, template_db_id)

    # 投稿リンクからchannel_id, message_tsを取得
    parsed = notion.parse_slack_link(fields.get("post_link"))
    origin_channel_id = parsed[0] if parsed else ""
    origin_ts = parsed[1] if parsed else ""

    button_value = encode_alert_button_value(
        notion_page_id=page_id,
        origin_channel=origin_channel_id,
        origin_ts=origin_ts,
        article_id=fields.get("article_name", ""),
    )

    blocks = build_48h_alert_blocks(
        post_link=fields.get("post_link"),
        post_text=fields.get("title", ""),
        poster=fields.get("poster"),
        origin_channel_id=origin_channel_id,
        button_value=button_value,
        rewarn_template_options=rewarn_options,
    )

    try:
        resp = slack.chat_postMessage(
            channel=admin_channel,
            text="⏰ 48時間経過：投稿が未削除です",
            blocks=blocks,
            **({"thread_ts": admin_ts} if admin_ts else {}),
        )
        logger.info("[48h_NOTIFIED] Sent to %s/%s", admin_channel, admin_ts)
        return resp["ts"]
    except Exception as e:
        logger.error("Failed to send 48h notification: %s", e)
        return None


def _undo_unless_recorded(
    slack: WebClient,
    notion: NotionClient,
    page_id: str,
    channel: str,
    ts: str,
    is_recorded: Callable[[dict[str, Any]], bool],
) -> bool:
    """通知のあとの Notion 更新が失敗したときの後始末。

    次回の定期処理で送り直すので、通知が重ならないように今の通知を消す。
    タイムアウトなどで実際には更新できていれば、通知を残して True を返す。
    確かめられないときは、通知を失わないように残す（次回に重なることがある）。
    """
    page = notion.get_page(page_id)
    if page is None:
        return False
    if is_recorded(page):
        return True
    try:
        slack.chat_delete(channel=channel, ts=ts)
    except Exception as e:
        logger.error("Failed to delete unrecorded notification (%s/%s): %s", channel, ts, e)
    return False


def _expire(
    slack: WebClient,
    notion: NotionClient,
    fields: dict,
    stats: dict[str, int],
    notion_api_key: str,
    template_db_id: str,
) -> None:
    """48h経過通知を送り、送れたら期限超過にする。

    送信か更新に失敗したら 警告済み のままにして、次回の定期処理でやり直す。
    """
    page_id = fields["page_id"]
    has_thread = bool(fields.get("admin_channel_id") and fields.get("admin_message_ts"))

    if not has_thread:
        # 初回通知の無いレコード（一括判定など）は、ワークスペースの通知先に新しく送る
        team_id = fields.get("team_id")
        channel = _installation_param(team_id, "alert_channel_id") if team_id else ""
        if team_id and not channel:
            logger.error("Alert channel not available: %s", page_id)
            stats["errors"] += 1
            return
        if not channel:
            # team_id も無く、待っても通知先は決まらない。期限超過だけは記録する
            logger.error("No destination for 48h notification: %s", page_id)
            if notion.mark_48h_over(page_id):
                stats["expired"] += 1
                stats["expired_unnotified"] += 1
            else:
                stats["errors"] += 1
            return
        fields = {**fields, "admin_channel_id": channel, "admin_message_ts": ""}

    channel = fields["admin_channel_id"]
    sent_ts = _send_48h_notification(
        slack, notion, fields, page_id,
        notion_api_key=notion_api_key,
        template_db_id=template_db_id,
    )
    if not sent_ts:
        stats["errors"] += 1
        return

    if not notion.mark_48h_over(page_id) and not _undo_unless_recorded(
        slack, notion, page_id, channel, sent_ts,
        is_recorded=lambda page: NotionClient.extract_status(page) != "警告済み",
    ):
        logger.error("Failed to mark 期限超過: %s", page_id)
        stats["errors"] += 1
        return

    logger.info("[48h_OVER] Notified and status updated: %s", page_id)
    stats["expired"] += 1
    stats["notified_48h"] += 1
    if not has_thread and not notion.update_admin_notification(page_id, channel, sent_ts):
        # 以後の削除の通知などが届かないだけなので、やり直しはしない
        logger.error("Failed to save notification destination: %s", page_id)
        stats["errors"] += 1


def _notify_deleted(slack: WebClient, fields: dict) -> bool:
    """管理chのスレッドに「投稿が削除されました」を通知。通知先が無ければ何もせず True"""
    admin_channel = fields.get("admin_channel_id")
    admin_ts = fields.get("admin_message_ts")
    if not admin_channel or not admin_ts:
        return True
    try:
        slack.chat_postMessage(
            channel=admin_channel,
            thread_ts=admin_ts,
            text="✅ 投稿が削除されました。対応ステータスを「対応終了」に更新しました。",
        )
        logger.info("[DELETED_NOTIFIED] Thread reply sent to %s/%s", admin_channel, admin_ts)
        return True
    except Exception as e:
        logger.error("Failed to send deletion notification: %s", e)
        return False


def _close_deleted(
    slack: WebClient, notion: NotionClient, fields: dict, stats: dict[str, int], count_key: str,
) -> None:
    """削除された投稿のレコードを対応終了にする。

    更新できたときだけ通知する。失敗したら次回の定期処理でやり直す。
    """
    page_id = fields["page_id"]
    if not notion.mark_closed(page_id):
        logger.error("Failed to mark 対応終了: %s", page_id)
        stats["errors"] += 1
        return
    stats[count_key] += 1
    if not _notify_deleted(slack, fields):
        stats["errors"] += 1


def _process_each(
    pages: list[dict[str, Any]], stats: dict[str, int], process: Callable[[dict[str, Any]], None],
) -> None:
    """レコードを 1 件ずつ処理する。1 件の失敗で残りを止めず、errors に数えて続ける"""
    for page in pages:
        try:
            process(page)
        except Exception as e:
            logger.error("Record processing failed (%s): %s: %s", page.get("id"), type(e).__name__, e)
            stats["errors"] += 1


def process_reminders(
    notion: NotionClient,
    hours_threshold: int = 48,
    dry_run: bool = False,
    slack_clients: Optional[dict[str, WebClient]] = None,
    notion_api_key: str = "",
    template_db_id: str = "",
) -> dict[str, int]:
    """Notionポーリングによる 48h経過通知・削除検知のメインロジック

    警告済み のレコードを取得し、以下を処理:
    - 投稿削除済み → 対応終了 + 管理ch通知
    - 警告送信日時あり + hours_threshold経過 → 管理chに通知（ボタン付き）→ 送れたら 期限超過

    Args:
        notion: NotionClient インスタンス
        hours_threshold: 警告後何時間で48h_Overにするか
        dry_run: Trueの場合、実際の送信・更新をしない
        slack_clients: ワークスペース名 -> WebClient のマッピング（マルチワークスペース対応）
        notion_api_key: テンプレートDB取得用（空ならフォールバック使用）
        template_db_id: テンプレートDBのID（空ならフォールバック使用）
    """
    if slack_clients is None:
        slack_clients = {}

    stats: dict[str, int] = {
        "queried": 0,
        "skipped_not_elapsed": 0,
        "skipped_no_link": 0,
        "skipped_no_client": 0,
        "already_deleted": 0,
        "expired": 0,
        "errors": 0,
        "notified_48h": 0,
        "expired_unnotified": 0,
    }

    pages = notion.query_approved_unreminded()
    stats["queried"] = len(pages)
    logger.info("Found %d approved records", len(pages))

    def _remind(page: dict[str, Any]) -> None:
        fields = notion.extract_reminder_fields(page)
        page_id: str = fields["page_id"]
        title: str = fields["title"][:TITLE_TRUNCATE_LEN]

        # 対象条文 Relation から条文名を解決
        if fields.get("article_page_id"):
            article_name = notion.get_article_name(fields["article_page_id"])
            if article_name:
                fields["article_name"] = article_name

        parsed = notion.parse_slack_link(fields["post_link"])
        if not parsed:
            logger.warning("[SKIP] No valid post_link: %s", title)
            stats["skipped_no_link"] += 1
            return

        channel_id, message_ts, workspace = parsed
        client = _resolve_slack_client(workspace, slack_clients, team_id=fields.get("team_id"))
        if client is None:
            stats["skipped_no_client"] += 1
            return

        state = check_message_exists(
            client, channel_id, message_ts, notion.parse_slack_thread_ts(fields["post_link"]),
        )
        if state is MessageState.UNKNOWN:
            logger.warning("[SKIP] Message existence unknown: %s", page_id)
            stats["errors"] += 1
            return
        if state is MessageState.DELETED:
            logger.info("[DELETED] Message already deleted: %s", title)
            if dry_run:
                stats["already_deleted"] += 1
            else:
                _close_deleted(client, notion, fields, stats, "already_deleted")
            return

        # 警告送信日時が空のレコードはスキップ（Slackボタン未押下 or Notion手動で状態変更された異常系）
        if fields["warning_sent_at"] is None:
            logger.info("[SKIP] warning_sent_at is empty: %s", title)
            stats["skipped_not_elapsed"] += 1
            return

        # 警告送信日時あり → 閾値経過チェック → 管理ch通知 + ステータスを 期限超過 に更新
        if not notion.is_past_threshold(fields["warning_sent_at"], hours_threshold):
            logger.info("[SKIP] Not yet %dh: %s", hours_threshold, title)
            stats["skipped_not_elapsed"] += 1
            return

        if dry_run:
            logger.info("[DRY RUN] Would mark 期限超過: %s", title)
            stats["expired"] += 1
        else:
            _expire(client, notion, fields, stats, notion_api_key, template_db_id)

    _process_each(pages, stats, _remind)
    return stats


def process_deletion_check(
    notion: NotionClient,
    dry_run: bool = False,
    slack_clients: Optional[dict[str, WebClient]] = None,
) -> dict[str, int]:
    """全アクティブレコード（警告済み・期限超過・再警告済み）の削除チェック

    投稿が削除されていたら対応終了に更新し、管理chに通知する。
    process_remindersの削除チェックは警告済みのみ対象なので、
    期限超過・再警告済みはこの関数でカバーする。
    """
    if slack_clients is None:
        slack_clients = {}

    stats: dict[str, int] = {
        "queried": 0,
        "deleted": 0,
        "alive": 0,
        "skipped_no_link": 0,
        "skipped_no_client": 0,
        "errors": 0,
    }

    pages = notion.query_active_violations()
    stats["queried"] = len(pages)
    logger.info("Found %d active violations for deletion check", len(pages))

    def _check(page: dict[str, Any]) -> None:
        fields = notion.extract_reminder_fields(page)
        page_id: str = fields["page_id"]
        title: str = fields["title"][:TITLE_TRUNCATE_LEN]

        parsed = notion.parse_slack_link(fields["post_link"])
        if not parsed:
            stats["skipped_no_link"] += 1
            return

        channel_id, message_ts, workspace = parsed
        client = _resolve_slack_client(
            workspace, slack_clients, team_id=fields.get("team_id"),
        )
        if client is None:
            stats["skipped_no_client"] += 1
            return

        state = check_message_exists(
            client, channel_id, message_ts, notion.parse_slack_thread_ts(fields["post_link"]),
        )
        if state is MessageState.UNKNOWN:
            logger.warning("[SKIP] Message existence unknown: %s", page_id)
            stats["errors"] += 1
            return
        if state is MessageState.EXISTS:
            stats["alive"] += 1
            return

        logger.info("[DELETED] Message deleted: %s", title)
        if dry_run:
            stats["deleted"] += 1
        else:
            _close_deleted(client, notion, fields, stats, "deleted")

    _process_each(pages, stats, _check)
    return stats


def _resend_alert(
    slack: WebClient,
    notion: NotionClient,
    page: dict[str, Any],
    fields: dict,
    channel: str,
    warning_options: Optional[list[tuple[str, str]]],
) -> bool:
    """違反の通知を送り直し、通知先を記録する"""
    page_id = fields["page_id"]
    origin_channel_id, origin_ts, _ = notion.parse_slack_link(fields["post_link"])
    article_name = (
        notion.get_article_name(fields["article_page_id"]) if fields.get("article_page_id") else None
    )
    alert = notion.extract_alert_fields(page)

    blocks = build_violation_alert_blocks(
        author_user_id=None,
        author_display=fields.get("poster"),
        origin_channel_id=origin_channel_id,
        post_link=fields["post_link"],
        post_ts=origin_ts,
        post_text=fields.get("title", ""),
        detection_method=alert["method"],
        confidence=alert["confidence"],
        rationale=alert["reason"],
        guideline_article=article_name,
        categories=alert["categories"],
        button_value=encode_alert_button_value(
            notion_page_id=page_id,
            trace_id=f"recover:{page_id}",
            origin_channel=origin_channel_id,
            origin_ts=origin_ts,
            article_id=article_name or "",
        ),
        warning_template_options=warning_options,
    )
    try:
        sent_ts = slack.chat_postMessage(
            channel=channel, text="〖違反検知アラート〗（再送）", blocks=blocks,
        )["ts"]
    except Exception as e:
        logger.error("Failed to resend violation alert: %s", e)
        return False

    return bool(
        notion.update_admin_notification(page_id, channel, sent_ts)
    ) or _undo_unless_recorded(
        slack, notion, page_id, channel, sent_ts,
        is_recorded=lambda p: bool(NotionClient.extract_reminder_fields(p)["admin_message_ts"]),
    )


def process_unnotified(
    notion: NotionClient,
    slack_clients: Optional[dict[str, WebClient]] = None,
    notion_api_key: str = "",
    template_db_id: str = "",
) -> dict[str, int]:
    """通知が届いていない 未対応 の違反を回収し、管理chに送り直す。

    Lambda A が記録のあとで通知の送信に失敗すると、記録だけが残って誰も気づけない。
    失敗したら次回にやり直す。1 回の件数には上限を置き、残りは次回に回す。
    """
    stats: dict[str, int] = {
        "queried": 0,
        "resent": 0,
        "skipped_deleted": 0,
        "skipped_no_link": 0,
        "skipped_no_client": 0,
        "errors": 0,
    }

    pages = notion.query_unnotified(UNNOTIFIED_MIN_AGE_MINUTES, UNNOTIFIED_MAX_AGE_HOURS)
    stats["queried"] = len(pages)
    if not pages:
        return stats
    logger.info("Found %d unnotified violations", len(pages))
    warning_options = _template_options("警告", notion_api_key, template_db_id)

    def _recover(page: dict[str, Any]) -> None:
        fields = notion.extract_reminder_fields(page)
        page_id: str = fields["page_id"]
        team_id = fields.get("team_id")

        parsed = notion.parse_slack_link(fields["post_link"])
        if not parsed:
            logger.error("Cannot recover without post_link: %s", page_id)
            stats["skipped_no_link"] += 1
            return
        channel_id, message_ts, workspace = parsed
        client = _resolve_slack_client(workspace, slack_clients or {}, team_id=team_id)
        if client is None:
            stats["skipped_no_client"] += 1
            return

        state = check_message_exists(
            client, channel_id, message_ts, notion.parse_slack_thread_ts(fields["post_link"]),
        )
        if state is MessageState.DELETED:
            stats["skipped_deleted"] += 1
            return
        alert_channel = _installation_param(team_id, "alert_channel_id") if team_id else ""
        if state is MessageState.UNKNOWN or not alert_channel:
            logger.error("Cannot recover now, retry next run: %s", page_id)
            stats["errors"] += 1
            return

        if _resend_alert(client, notion, page, fields, alert_channel, warning_options):
            stats["resent"] += 1
        else:
            stats["errors"] += 1

    _process_each(pages[:MAX_RECOVERIES_PER_RUN], stats, _recover)
    return stats
