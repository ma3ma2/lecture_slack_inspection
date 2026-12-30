"""ISS-07 app_batch は app_inspect と同じ構成で判定する（#33 の A-10 で修正）

docs/requirements/issues.md: ISS-07 app_batch は旧方式のまま
以前は OPENAI_MODEL も LLM_PROVIDER も読まず、gpt-4o-mini の llm_score 方式で判定していた。
"""

import pytest

from app_batch.services.config import load_config as load_batch_config
from app_inspect.services.config import load_config as load_inspect_config


@pytest.mark.parametrize("provider", [None, "openai", "bedrock"])
def test_batch_judge_config_matches_app_inspect(mocker, monkeypatch, provider):
    """同じ環境変数なら、判定に使う設定が app_inspect と app_batch で一致することを確かめる。"""
    if provider:
        monkeypatch.setenv("LLM_PROVIDER", provider)
    else:
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setenv("NOTION_WS_LIST_DB_ID", "ws_list")
    for app in ("app_batch", "app_inspect"):
        mocker.patch(f"{app}.services.config.get_parameter_by_name", return_value="xoxb-dummy")
        mocker.patch(f"{app}.services.config.get_secret", return_value="sk-dummy")

    batch, inspect_cfg = load_batch_config("T_TEST"), load_inspect_config("T_TEST")

    for name in (
        "openai_model", "llm_provider", "bedrock_model_id", "aws_region",
        "notion_articles_db_id", "notion_ws_list_db_id",
    ):
        assert getattr(batch, name) == getattr(inspect_cfg, name), name
