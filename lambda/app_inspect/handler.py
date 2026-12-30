import base64
import json
from typing import Any, Callable

from openai import OpenAI
from slack_sdk import WebClient
from slack_sdk.signature import SignatureVerifier

from common.health import write_health
from common.notion_client import NotionClient
from common.observability import Timer, build_context, emit_metric, log_error, log_info

from .components.slack_event_parser import parse_slack_message_event
from .services.config import load_config, load_signing_secret
from .services.inspection_flow import handle_edited_message, handle_new_message
from .services.moderation import run_moderation
from .services.models import ModerationResult

SERVICE = "app_inspect"

# Bedrock の判定に使う合計時間の上限。残りは Notion・Slack・ログ・ヘルスの処理に残す。
# Lambda A のタイムアウト（infra_stack.py の 30 秒）を変えるときは見直すこと
MAX_LLM_BUDGET_SECONDS = 22.0
RESERVED_SECONDS_AFTER_LLM = 8.0


def _decode_body(event: dict) -> str:
    body = event.get("body", "") or ""
    if event.get("isBase64Encoded"):
        body = base64.b64decode(body).decode("utf-8")
    return body


def _llm_budget_seconds(aws_context: Any) -> float:
    """Lambda の残り時間から、判定に使ってよい秒数を求める。"""
    get_remaining = getattr(aws_context, "get_remaining_time_in_millis", None)
    remaining_ms = get_remaining() if callable(get_remaining) else None
    if not isinstance(remaining_ms, (int, float)):
        return MAX_LLM_BUDGET_SECONDS
    return min(MAX_LLM_BUDGET_SECONDS, remaining_ms / 1000 - RESERVED_SECONDS_AFTER_LLM)


def _build_llm_client(cfg: Any, aws_context: Any = None):
    """判定に使う LLM クライアントを組み立てる。

    LLM_PROVIDER=bedrock のときだけ Bedrock(Nova) のアダプタを返す。
    既定は従来どおり OpenAI（環境変数を足さなければ挙動は変わらない）。
    """
    if str(getattr(cfg, "llm_provider", "openai")).lower() == "bedrock":
        from app_inspect.services.bedrock_client import BedrockChatClient

        return BedrockChatClient(
            model_id=getattr(cfg, "bedrock_model_id", None),
            region_name=getattr(cfg, "aws_region", None),
            time_budget_seconds=_llm_budget_seconds(aws_context),
        )
    return OpenAI(api_key=cfg.openai_api_key)


def _build_moderation_executor(
    context: Any, cfg: Any, notion: NotionClient, team_id: str, aws_context: Any = None,
) -> Callable[[str], ModerationResult]:
    def _moderate(text: str) -> ModerationResult:
        log_info(context, action="start_moderation", text_length=len(text))
        inference_timer = Timer()

        if cfg.use_mock_openai:
            is_mock_violation = "違反" in text
            result = ModerationResult(
                is_violation=is_mock_violation,
                severity="medium",
                categories=["mock_test"],
                rationale="[MOCK] 違反ワード検知",
                recommended_reply="[MOCK] 削除を推奨します",
                confidence=0.9,
                article_id="mock_article_123",
                method="Mock",
            )
        else:
            # WS ローカルルール条文を Notion から取得 (失敗しても本体処理は続行)
            extra_articles: list = []
            try:
                ws_page_id = notion.query_workspace_page_id(team_id)
                if ws_page_id:
                    extra_articles = notion.query_workspace_local_rules(ws_page_id)
                    log_info(
                        context, action="local_rules_fetched",
                        team_id=team_id, count=len(extra_articles),
                    )
                else:
                    log_info(
                        context, action="local_rules_skipped",
                        team_id=team_id, reason="no_ws_page_id",
                    )
            except Exception as e:
                log_error(context, action="fetch_local_rules", error=e)

            llm_client = _build_llm_client(cfg, aws_context)

            result = run_moderation(
                llm_client,
                cfg.openai_model,
                text,
                extra_articles=extra_articles,
            )

        emit_metric(context, "InferenceLatencyMs", inference_timer.ms(), unit="Milliseconds")
        return result

    return _moderate


def lambda_handler(event: dict, context: Any) -> dict:
    aws_context = context
    context = build_context(event, aws_context, service=SERVICE)
    total_timer = Timer()
    log_info(context, action="request_received")

    try:
        raw_headers = event.get("headers") or {}
        lower_headers = {k.lower(): v for k, v in raw_headers.items()}
        retry_num = lower_headers.get("x-slack-retry-num")
        if retry_num:
            retry_reason = lower_headers.get("x-slack-retry-reason") or ""
            # http_timeout は最初の 1 回がまだ動いているので捨てる。ほかの理由や理由の無い
            # 送り直しは、最初の 1 回が届いていないことがあるので通常どおり処理する。
            # 処理済みだった場合は、記録の前の重複チェックで止まる
            if retry_reason == "http_timeout":
                log_info(context, action="retry_skip", retry_num=retry_num, retry_reason=retry_reason)
                return {"statusCode": 200, "body": "ok"}
            log_info(context, action="retry_process", retry_num=retry_num, retry_reason=retry_reason)

        body = _decode_body(event)
        headers = event.get("headers") or {}
        verifier = SignatureVerifier(load_signing_secret())
        if not verifier.is_valid_request(body, headers):
            log_info(
                context,
                action="verify_signature",
                result="fail",
                detail="invalid signature",
            )
            return {"statusCode": 401, "body": "invalid signature"}

        try:
            body_json = json.loads(body)
        except Exception as e:
            log_error(context, action="parse_json", error=e)
            return {"statusCode": 400, "body": "invalid json"}

        if body_json.get("type") == "url_verification":
            log_info(context, action="url_verification", result="success")
            return {
                "statusCode": 200,
                "headers": {"Content-Type": "application/json"},
                "body": json.dumps({"challenge": body_json.get("challenge", "")}),
            }

        team_id = body_json.get("team_id") or context.slack_team_id
        if not team_id:
            log_info(context, action="missing_team_id", result="fail")
            return {"statusCode": 400, "body": "missing team_id"}

        inspect_event = parse_slack_message_event(body_json, default_team_id=team_id)
        if inspect_event is None:
            return {"statusCode": 200, "body": "ignored"}

        cfg = load_config(team_id)
        slack_client = WebClient(token=cfg.slack_bot_token)

        # 運営者 (松尾研スタッフ) の投稿は監視対象外
        user_id = body_json.get("event", {}).get("user")
        if user_id:
            user_info = slack_client.users_info(user=user_id)
            user_name = user_info.get("user", {}).get("real_name", "")
            if "松尾研" in user_name:
                return {"statusCode": 200, "body": "ignored_admin"}

        notion = NotionClient(
            cfg.notion_api_key,
            cfg.notion_db_id,
            articles_db_id=cfg.notion_articles_db_id,
            ws_list_db_id=cfg.notion_ws_list_db_id,
        )
        moderate_text = _build_moderation_executor(context, cfg, notion, team_id, aws_context)

        # 本体が握った失敗の種類。Slack への応答は 200 のままなので、ヘルスはこれで判定する
        failures: list[str] = []
        if inspect_event.kind == "new_message":
            response = handle_new_message(
                context=context,
                cfg=cfg,
                inspect_event=inspect_event,
                slack_client=slack_client,
                notion=notion,
                moderate_text=moderate_text,
                failures=failures,
            )
        else:
            response = handle_edited_message(
                context=context,
                cfg=cfg,
                inspect_event=inspect_event,
                slack_client=slack_client,
                notion=notion,
                moderate_text=moderate_text,
                failures=failures,
            )

        emit_metric(context, "TotalLatencyMs", total_timer.ms(), unit="Milliseconds")
        if failures:
            write_health(SERVICE, "エラー", " / ".join(failures), notion_api_key=cfg.notion_api_key)
        else:
            write_health(SERVICE, "正常", notion_api_key=cfg.notion_api_key)
        return response

    except Exception as e:
        log_error(context, action="handler_process", error=e)
        emit_metric(context, "handler_error", 1)
        write_health(SERVICE, "エラー", str(e))
        return {"statusCode": 200, "body": "error_handled"}
