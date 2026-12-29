"""app_inspect の load_config が LLM プロバイダの設定を読むことのテスト"""
import pytest

from app_inspect.services.config import load_config


@pytest.fixture(autouse=True)
def _mock_ssm(mocker):
    mocker.patch("app_inspect.services.config.get_secret", return_value="s")
    mocker.patch("app_inspect.services.config.get_parameter_by_name", return_value="p")


def test_llm_provider_defaults_to_openai(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert load_config("T1").llm_provider == "openai"


def test_llm_provider_bedrock_uses_default_model_and_region(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")
    # Lambda では AWS_REGION にスタックのリージョンが入る。Bedrock の呼び出し先には使わない
    monkeypatch.setenv("AWS_REGION", "ap-northeast-1")
    cfg = load_config("T1")
    assert cfg.llm_provider == "bedrock"
    assert cfg.bedrock_model_id == "us.amazon.nova-lite-v1:0"
    assert cfg.aws_region == "us-east-1"
