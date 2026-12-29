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


def _lambda_environment(app_name: str) -> dict:
    functions = _make_template().find_resources("AWS::Lambda::Function", {
        "Properties": {"ImageConfig": {"Command": [f"{app_name}.handler.lambda_handler"]}},
    })
    (function,) = functions.values()
    return function["Properties"]["Environment"]["Variables"]


def test_llm_provider_and_detection_mode_parameters():
    """判定の構成（Bedrock + luna_verify）を CDK パラメータで選べることを確認"""
    template = _make_template()
    template.has_parameter("LLMProvider", {
        "Type": "String",
        "Default": "bedrock",
        "AllowedValues": ["bedrock", "openai"],
    })
    template.has_parameter("DetectionMode", {
        "Type": "String",
        "Default": "auto",
        "AllowedValues": ["auto", "llm_score", "decisions", "luna", "luna_verify"],
    })


def test_lambda_a_receives_detection_settings():
    """Lambda A に判定の設定が渡り、既定のまま使うものは渡していないことを確認"""
    env = _lambda_environment("app_inspect")
    assert env["LLM_PROVIDER"] == {"Ref": "LLMProvider"}
    assert env["DETECTION_MODE"] == {"Ref": "DetectionMode"}
    # AWS_REGION は Lambda の予約済み環境変数なので、設定するとデプロイに失敗する
    for name in ("AWS_REGION", "BEDROCK_MODEL_ID", "RECORD_DETECTION_FAILURE"):
        assert name not in env


def test_lambda_e_detection_mode_is_fixed_to_auto():
    """Lambda E（バッチ）は DetectionMode パラメータを参照せず、auto 固定であることを確認"""
    assert _lambda_environment("app_batch")["DETECTION_MODE"] == "auto"


def test_bedrock_permission_is_limited_to_lambda_a_and_nova_lite():
    """Bedrock の権限が Lambda A だけにあり、使う推論プロファイルに絞られていることを確認"""
    profile_arn = {"Fn::Join": ["", [
        "arn:aws:bedrock:us-east-1:",
        {"Ref": "AWS::AccountId"},
        ":inference-profile/us.amazon.nova-lite-v1:0",
    ]]}
    statements = [
        (logical_id, statement)
        for logical_id, policy in _make_template().find_resources("AWS::IAM::Policy").items()
        for statement in policy["Properties"]["PolicyDocument"]["Statement"]
        if "bedrock:" in str(statement["Action"])
    ]
    assert all(logical_id.startswith("LambdaAAppInspect") for logical_id, _ in statements)
    assert [statement for _, statement in statements] == [
        {"Action": "bedrock:InvokeModel", "Effect": "Allow", "Resource": profile_arn},
        {
            "Action": "bedrock:InvokeModel",
            "Effect": "Allow",
            "Resource": [
                f"arn:aws:bedrock:{region}::foundation-model/amazon.nova-lite-v1:0"
                for region in ("us-east-1", "us-east-2", "us-west-2")
            ],
            "Condition": {"StringEquals": {"bedrock:InferenceProfileArn": profile_arn}},
        },
    ]
