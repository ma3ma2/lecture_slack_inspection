import os
from dataclasses import dataclass
from common.secret_manager import get_secret, get_parameter_by_name

@dataclass(frozen=True)
class InspectConfig:
    slack_bot_token: str
    slack_signing_secret: str
    alert_private_channel_id: str

    openai_api_key: str
    openai_model: str

    notion_api_key: str
    notion_db_id: str
    notion_template_db_id: str
    notion_articles_db_id: str
    notion_ws_list_db_id: str

    min_severity_to_alert: str

    use_mock_openai: bool

    # --- 判定に使う LLM プロバイダ（Bedrock 差し替え用） -------------------
    # llm_provider: "openai"（既定）または "bedrock"
    # 既定を openai にしてあるので、環境変数を足さない限り従来どおり動く。
    llm_provider: str = "openai"
    bedrock_model_id: str = "us.amazon.nova-lite-v1:0"
    aws_region: str = "us-east-1"

    # 「判定できなかった」を「違反なし」と分けて扱うか (ISS-01)。
    # 環境変数 RECORD_DETECTION_FAILURE=true のときだけ有効。既定は従来どおり。
    record_detection_failure: bool = False

DEFAULT_MIN_SEVERITY = "low"


def _min_severity(raw: str) -> str:
    """通知する重大度の下限。空や不正な値は既定値にする（違反のときだけ落ちて見逃すのを防ぐ）"""
    value = raw.strip().lower()
    if value in ("low", "medium", "high"):
        return value
    if value:
        print("MIN_SEVERITY_TO_ALERT is invalid; using the default")
    return DEFAULT_MIN_SEVERITY


def load_signing_secret() -> str:
    return get_secret("SLACK_SIGNING_SECRET_PARAM_NAME")

def load_config(team_id: str) -> InspectConfig:
    def _get_env(name: str, required: bool = False, default: str = "") -> str:
        v = os.getenv(name, default)
        if required and not v:
            raise RuntimeError(f"Missing env var: {name}")
        return v

    prefix = _get_env("SLACK_INSTALLATION_PARAM_PREFIX", default="/slack/installation").rstrip("/")
    slack_bot_token = get_parameter_by_name(f"{prefix}/{team_id}/bot_token")
    alert_channel_id = get_parameter_by_name(f"{prefix}/{team_id}/alert_channel_id")

    if not slack_bot_token:
        raise RuntimeError(f"Missing Slack bot token for team {team_id}.")
    
    if not alert_channel_id:
        raise RuntimeError(f"Missing alert channel ID for team {team_id}.")

    return InspectConfig(
        slack_bot_token=slack_bot_token,
        slack_signing_secret=load_signing_secret(),
        openai_api_key=get_secret("OPENAI_API_KEY_PARAM_NAME"),
        notion_api_key=get_secret("NOTION_API_KEY_PARAM_NAME"),
        alert_private_channel_id=alert_channel_id,
        notion_db_id=_get_env("NOTION_DB_ID"),
        notion_template_db_id=_get_env("NOTION_TEMPLATE_DB_ID"),
        notion_articles_db_id=_get_env("NOTION_ARTICLES_DB_ID"),
        notion_ws_list_db_id=_get_env("NOTION_WS_LIST_DB_ID"),
        openai_model=_get_env("OPENAI_MODEL"),
        min_severity_to_alert=_min_severity(_get_env("MIN_SEVERITY_TO_ALERT")),
        use_mock_openai=_get_env("USE_MOCK_OPENAI", default="false").lower() == "true",
        llm_provider=_get_env("LLM_PROVIDER", default="openai").strip().lower(),
        record_detection_failure=_get_env("RECORD_DETECTION_FAILURE", default="false").strip().lower() == "true",
    )