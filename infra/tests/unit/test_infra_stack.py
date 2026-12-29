from functools import lru_cache

import aws_cdk as core
import aws_cdk.assertions as assertions

from stacks.infra_stack import InfraStack


@lru_cache(maxsize=1)
def _make_template() -> assertions.Template:
    """共通のスタックテンプレートを生成するヘルパー"""
    app = core.App()
    stack = InfraStack(app, "infra")
    return assertions.Template.from_stack(stack)


def test_lambda_functions_created():
    """アプリの Lambda 6つ（DockerImage形式）と、CDK のログ保持用 Lambda 1つだけが作られることを確認"""
    template = _make_template()
    template.resource_count_is("AWS::Lambda::Function", 7)
    template.resource_properties_count_is("AWS::Lambda::Function", {"PackageType": "Image"}, 6)
    for app_name in ("app_inspect", "app_alert", "app_oauth", "app_remind", "app_batch", "app_admin"):
        template.resource_properties_count_is("AWS::Lambda::Function", {
            "PackageType": "Image",
            "ImageConfig": {"Command": [f"{app_name}.handler.lambda_handler"]},
        }, 1)


def test_lambda_a_environment_variables():
    """Lambda A (app_inspect) の環境変数にSSMパラメータ名が設定されていることを確認"""
    template = _make_template()
    template.has_resource_properties("AWS::Lambda::Function", {
        "PackageType": "Image",
        "ImageConfig": {"Command": ["app_inspect.handler.lambda_handler"]},
        "Environment": {
            "Variables": assertions.Match.object_like({
                "SLACK_INSTALLATION_PARAM_PREFIX": {"Ref": "SlackInstallationParamPrefix"},
                "SLACK_SIGNING_SECRET_PARAM_NAME": {"Ref": "SlackSigningSecretParamName"},
                "OPENAI_API_KEY_PARAM_NAME": {"Ref": "OpenAIApiKeyParamName"},
                "NOTION_API_KEY_PARAM_NAME": {"Ref": "NotionApiKeyParamName"},
            })
        },
    })
    # 参照先の CDK パラメータの既定値（SSM パラメータ名）
    for parameter, default in {
        "SlackInstallationParamPrefix": "/slack/installation",
        "SlackSigningSecretParamName": "/slack/signing/secret",
        "OpenAIApiKeyParamName": "/openai/api/key",
        "NotionApiKeyParamName": "/notion/api/key",
    }.items():
        template.has_parameter(parameter, {"Type": "String", "Default": default})


def test_apigw_created():
    """API Gatewayが正しい名前・エンドポイント設定で作成されていることを確認"""
    template = _make_template()
    # EndpointConfiguration を指定しない = API Gateway の既定（EDGE）
    template.has_resource_properties("AWS::ApiGateway::RestApi", {
        "Name": "slack-bot-api",
        "EndpointConfiguration": assertions.Match.absent(),
    })
