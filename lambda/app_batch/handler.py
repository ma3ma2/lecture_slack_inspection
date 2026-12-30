"""Lambda E (app_batch) — 過去メッセージ一括スキャン

CloudShell から `aws lambda invoke` で起動する。
詳細: AIE09BOT_experiments/docs/batch_scan_plan.md
"""
import time
from typing import Any, Optional
from slack_sdk import WebClient
from openai import OpenAI

from common.health import write_health
from common.observability import build_context, log, log_info, log_error, emit_metric, Timer
from common.notion_client import NotionClient
from app_inspect.services.moderation import run_moderation
from app_inspect.services.models import ModerationResult
from .services.config import load_config
from .services.scanner import iter_channel_messages

SERVICE = "app_batch"

# 残り時間がこれを切ったら、続きの位置を返して終わる。1 件の処理（LLM 最大 3 回 + Notion）より長くとる
STOP_BEFORE_TIMEOUT_MS = 120_000


def _build_llm_client(cfg: Any) -> Any:
    """app_inspect と同じ LLM_PROVIDER の設定で、判定に使うクライアントを作る。

    全件で使い回すので、app_inspect が 1 投稿ごとに付ける合計時間の上限は付けない。
    """
    if cfg.llm_provider == "bedrock":
        from app_inspect.services.bedrock_client import BedrockChatClient

        return BedrockChatClient(model_id=cfg.bedrock_model_id, region_name=cfg.aws_region)
    return OpenAI(api_key=cfg.openai_api_key)


def _is_time_running_out(aws_context: Any) -> bool:
    get_remaining = getattr(aws_context, "get_remaining_time_in_millis", None)
    return callable(get_remaining) and get_remaining() < STOP_BEFORE_TIMEOUT_MS


def _write_batch_health(cfg: Any, dry_run: bool, errors: int, record_errors: int) -> None:
    if dry_run:  # 試し実行では Notion に何も書かない。失敗は戻り値とログで分かる
        return
    counts = {"判定の失敗": errors, "違反ログの作成の失敗": record_errors}
    summary = " / ".join(f"{label}: {count}件" for label, count in counts.items() if count)
    write_health(SERVICE, "エラー" if summary else "正常", summary, notion_api_key=cfg.notion_api_key)


def lambda_handler(event: dict, context: Any) -> dict:
    ctx = build_context(event, context, service=SERVICE)
    timer = Timer()
    log_info(ctx, action="batch_start", payload=event)

    try:
        team_id = event.get("team_id")
        channel_id = event.get("channel_id")
        oldest = event.get("oldest")
        latest = event.get("latest")
        dry_run = bool(event.get("dry_run", False))

        if not team_id or not channel_id:
            return _error("team_id and channel_id are required")

        cfg = load_config(team_id)
        slack = WebClient(token=cfg.slack_bot_token)
        llm_client = None if cfg.use_mock_openai else _build_llm_client(cfg)
        notion = None
        if not (dry_run and cfg.use_mock_openai):
            notion = NotionClient(
                cfg.notion_api_key,
                cfg.notion_db_id,
                articles_db_id=cfg.notion_articles_db_id,
                ws_list_db_id=cfg.notion_ws_list_db_id,
            )

        # app_inspect と同じく、ワークスペースのローカルルールも判定に渡す
        extra_articles: list = []
        if not cfg.use_mock_openai:
            ws_page_id = notion.query_workspace_page_id(team_id)
            if ws_page_id:
                extra_articles = notion.query_workspace_local_rules(ws_page_id)

        scanned = 0
        violations = 0
        duplicates = 0
        errors = 0
        record_errors = 0
        last_ts: Optional[str] = None
        next_latest: Optional[str] = None

        for msg in iter_channel_messages(slack, channel_id, oldest=oldest, latest=latest, sleep_ms=cfg.sleep_ms):
            if scanned >= cfg.max_messages_per_invoke or _is_time_running_out(context):
                # 新しい順に読むので、続きは最後に読んだ投稿より古い側にある
                next_latest = last_ts
                log_info(ctx, action="stopped_before_end", next_latest=next_latest)
                break

            scanned += 1
            last_ts = msg.get("ts")
            text = msg.get("text", "").strip()
            if not text:
                continue

            result = _moderate(cfg, llm_client, text, extra_articles)
            if result.error:
                # 「違反なし」ではなく判定できていない。文言は入力の抜粋を含みうるので種類だけ残す
                errors += 1
                log(
                    "ERROR", ctx, action="judge", result="undetermined",
                    ts=msg.get("ts"), error_type=result.error.split(":", 1)[0],
                )
                continue
            if not result.is_violation:
                continue

            violations += 1

            if dry_run:
                log_info(
                    ctx,
                    action="dry_run_violation",
                    ts=msg.get("ts"),
                    text_length=len(text),
                    severity=result.severity,
                    article_id=result.article_id,
                    has_rationale=bool(result.rationale),
                )
                continue

            if notion.check_duplicate_violation(msg["ts"]):
                duplicates += 1
                continue

            if not _record_violation(notion, slack, cfg, team_id, channel_id, msg, result):
                record_errors += 1
                log("ERROR", ctx, action="notion_page_created", result="fail", ts=msg["ts"])

            if cfg.sleep_ms > 0:
                time.sleep(cfg.sleep_ms / 1000.0)

        emit_metric(ctx, "BatchScanned", scanned)
        emit_metric(ctx, "BatchViolations", violations)
        emit_metric(ctx, "BatchDuplicates", duplicates)
        emit_metric(ctx, "BatchErrors", errors + record_errors)
        emit_metric(ctx, "BatchTotalMs", timer.ms(), unit="Milliseconds")

        _write_batch_health(cfg, dry_run, errors, record_errors)

        result = {
            "ok": not (errors or record_errors),
            "scanned": scanned,
            "violations": violations,
            "duplicates": duplicates,
            "errors": errors,
            "record_errors": record_errors,
            "dry_run": dry_run,
            "next_latest": next_latest,
        }
        log_info(ctx, action="batch_done", **result)
        return result

    except Exception as e:
        log_error(ctx, action="batch_handler", error=e)
        if not event.get("dry_run"):
            write_health(SERVICE, "エラー", f"一括判定の中断: {type(e).__name__}")
        return _error(str(e))


def _moderate(cfg, llm_client, text: str, extra_articles: Optional[list] = None) -> ModerationResult:
    if cfg.use_mock_openai:
        is_mock = "違反" in text
        return ModerationResult(
            is_violation=is_mock,
            severity="medium",
            categories=["mock_test"],
            rationale="[MOCK] バッチスキャン",
            recommended_reply="",
            confidence=0.9,
            article_id="mock_article_123",
            method="バッチLLM",
        )
    result = run_moderation(
        llm_client,
        cfg.openai_model,
        text,
        extra_articles=extra_articles,
    )
    if result.is_violation:
        result = ModerationResult(
            is_violation=result.is_violation,
            severity=result.severity,
            categories=result.categories,
            rationale=result.rationale,
            recommended_reply=result.recommended_reply,
            confidence=result.confidence,
            article_id=result.article_id,
            method="バッチLLM",
        )
    return result


def _record_violation(notion, slack, cfg, team_id, channel_id, msg, result) -> bool:
    """違反を Notion に記録する。記録できなければ False"""
    raw_user_id = msg.get("user", "")
    profile_name = f"@{raw_user_id}"
    channel_name = channel_id
    workspace_name = team_id
    post_link = None

    try:
        if raw_user_id:
            u_res = slack.users_info(user=raw_user_id)
            p = u_res["user"]["profile"]
            profile_name = "@" + (p.get("display_name") or p.get("real_name") or raw_user_id)
        c_res = slack.conversations_info(channel=channel_id)
        channel_name = c_res["channel"]["name"]
        t_res = slack.team_info(team=team_id)
        workspace_name = t_res["team"]["name"]
        permalink_resp = slack.chat_getPermalink(channel=channel_id, message_ts=msg["ts"])
        post_link = permalink_resp.get("permalink")
    except Exception:
        pass

    page_id = notion.create_violation_log(
        post_content=msg.get("text", ""),
        user_id=profile_name,
        channel=channel_name,
        workspace=workspace_name,
        result="Violation",
        method="バッチLLM",
        reason=result.rationale,
        severity=result.severity,
        categories=result.categories,
        post_link=post_link,
        article_id=result.article_id,
        confidence=result.confidence,
        message_ts=msg["ts"],
        team_id=team_id,
    )

    if page_id and result.article_id:
        article_page_id = notion.find_article_page_id(result.article_id)
        if article_page_id:
            notion.set_article_relation(page_id, article_page_id)
    return bool(page_id)


def _error(msg: str) -> dict:
    return {"ok": False, "error": msg}
