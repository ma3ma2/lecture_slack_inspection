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
    for name in ("AWS_REGION", "BEDROCK_MODEL_ID"):
        assert name not in env


def test_detection_failure_recording_is_enabled_by_default():
    """判定不能を「違反なし」と分けて記録する設定が、既定で有効になっていることを確認"""
    _make_template().has_parameter("RecordDetectionFailure", {
        "Type": "String",
        "Default": "true",
        "AllowedValues": ["true", "false"],
    })
    env = _lambda_environment("app_inspect")
    assert env["RECORD_DETECTION_FAILURE"] == {"Ref": "RecordDetectionFailure"}


def test_lambda_a_timeout_matches_llm_time_budget():
    """Lambda A の上限が 30 秒であることを確認（app_inspect の Bedrock の時間配分の前提）"""
    _make_template().has_resource_properties("AWS::Lambda::Function", {
        "ImageConfig": {"Command": ["app_inspect.handler.lambda_handler"]},
        "Timeout": 30,
    })


def test_lambda_e_uses_the_same_judge_settings_as_lambda_a():
    """Lambda E（バッチ）の判定の構成が Lambda A と同じで、ヘルスも書けることを確認 (A-10)"""
    env_a, env_e = _lambda_environment("app_inspect"), _lambda_environment("app_batch")
    for name in (
        "OPENAI_MODEL", "LLM_PROVIDER", "DETECTION_MODE",
        "NOTION_ARTICLES_DB_ID", "NOTION_WS_LIST_DB_ID", "NOTION_HEALTH_DB_ID",
    ):
        assert env_e[name] == env_a[name], name


def test_bedrock_permission_is_limited_to_lambda_a_e_and_nova_lite():
    """Bedrock の権限が判定をする Lambda A・E だけにあり、使う推論プロファイルに絞られていることを確認"""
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
    expected = [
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
    for prefix in ("LambdaAAppInspect", "LambdaEAppBatch"):
        assert [s for logical_id, s in statements if logical_id.startswith(prefix)] == expected
    assert len(statements) == 2 * len(expected)


def _lambda_arn(app_name: str) -> dict:
    functions = _make_template().find_resources("AWS::Lambda::Function", {
        "Properties": {"ImageConfig": {"Command": [f"{app_name}.handler.lambda_handler"]}},
    })
    (logical_id,) = functions
    return {"Fn::GetAtt": [logical_id, "Arn"]}


def test_lambda_d_is_triggered_by_eventbridge_scheduler():
    """Lambda D の定期実行が EventBridge Scheduler 1件だけで、EventBridge ルールを使わないことを確認"""
    template = _make_template()
    # デプロイに使うロールに events:PutRule がないため、ルールが1件でもあるとデプロイに失敗する
    template.resource_count_is("AWS::Events::Rule", 0)
    template.resource_count_is("AWS::Scheduler::Schedule", 1)
    template.has_parameter("RemindScheduleMinutes", {"Type": "Number", "Default": 5})
    (role_id,) = _scheduler_roles()
    template.has_resource_properties("AWS::Scheduler::Schedule", {
        "ScheduleExpression": {"Fn::Join": ["", [
            "rate(", {"Ref": "RemindScheduleMinutes"}, " minutes)",
        ]]},
        "FlexibleTimeWindow": {"Mode": "OFF"},
        "State": "ENABLED",
        "Target": {
            "Arn": _lambda_arn("app_remind"),
            "RoleArn": {"Fn::GetAtt": [role_id, "Arn"]},
        },
    })


def _scheduler_roles() -> dict:
    """信頼ポリシーに Scheduler を含む IAM ロール"""
    return {
        logical_id: role
        for logical_id, role in _make_template().find_resources("AWS::IAM::Role").items()
        if "scheduler.amazonaws.com" in str(role["Properties"]["AssumeRolePolicyDocument"])
    }


def test_scheduler_role_can_only_invoke_lambda_d():
    """Scheduler の実行ロールの権限が Lambda D の起動だけに絞られていることを確認"""
    ((role_id, role),) = _scheduler_roles().items()
    properties = role["Properties"]
    assert properties["AssumeRolePolicyDocument"]["Statement"] == [{
        "Action": "sts:AssumeRole",
        "Effect": "Allow",
        "Principal": {"Service": "scheduler.amazonaws.com"},
    }]
    assert [
        statement
        for policy in properties["Policies"]
        for statement in policy["PolicyDocument"]["Statement"]
    ] == [{
        "Action": "lambda:InvokeFunction",
        "Effect": "Allow",
        "Resource": _lambda_arn("app_remind"),
    }]
    # インライン以外の経路で権限が増えていないこと
    assert "ManagedPolicyArns" not in properties
    for policy in _make_template().find_resources("AWS::IAM::Policy").values():
        assert {"Ref": role_id} not in policy["Properties"].get("Roles", [])


def test_gas_caller_user_is_disabled_by_default():
    """GAS 用 IAM ユーザーを作るかどうかをパラメータで選べ、既定では作らないことを確認"""
    template = _make_template()
    template.has_parameter("EnableGasCallerUser", {
        "Type": "String",
        "Default": "false",
        "AllowedValues": ["true", "false"],
    })
    template.has_condition("GasCallerUserEnabled", {
        "Fn::Equals": [{"Ref": "EnableGasCallerUser"}, "true"],
    })


def test_all_gas_caller_resources_have_the_condition():
    """GAS 用の User / AccessKey / Policy / Output すべてに Condition が付き、ほかには付かないことを確認"""
    template = _make_template().to_json()
    # ユーザーとアクセスキーは GAS 用の1件ずつだけ
    _make_template().resource_count_is("AWS::IAM::User", 1)
    _make_template().resource_count_is("AWS::IAM::AccessKey", 1)
    conditional = {
        logical_id: resource
        for logical_id, resource in template["Resources"].items()
        if resource.get("Condition") == "GasCallerUserEnabled"
    }
    assert sorted(resource["Type"] for resource in conditional.values()) == [
        "AWS::IAM::AccessKey",
        "AWS::IAM::Policy",
        "AWS::IAM::User",
    ]
    (user_id,) = [k for k, v in conditional.items() if v["Type"] == "AWS::IAM::User"]
    (policy,) = [v for v in conditional.values() if v["Type"] == "AWS::IAM::Policy"]
    assert policy["Properties"]["Users"] == [{"Ref": user_id}]
    assert [s["Action"] for s in policy["Properties"]["PolicyDocument"]["Statement"]] == ["execute-api:Invoke"]
    assert [k for k, v in template["Outputs"].items() if v.get("Condition") == "GasCallerUserEnabled"] == [
        "OAuthAllowlistGasCallerAccessKeyId",
    ]
    # Condition のないものが GAS 用リソースを参照していると、false のときデプロイに失敗する
    for section in ("Resources", "Outputs"):
        for name, body in template[section].items():
            if body.get("Condition") != "GasCallerUserEnabled":
                assert not [k for k in conditional if f"'{k}'" in str(body)], name


def test_min_severity_accepts_only_known_values():
    """空文字などで既定値を上書きできないことを確認 (A-12)"""
    _make_template().has_parameter("MinSeverityToAlert", {
        "Type": "String",
        "Default": "low",
        "AllowedValues": ["low", "medium", "high"],
    })


def _ssm_permissions(role_prefix: str) -> dict[str, set[str]]:
    """Lambda の SSM 権限を {アクション: パラメータ名の CDK パラメータ} で返す"""
    permissions: dict[str, set[str]] = {}
    for logical_id, policy in _make_template().find_resources("AWS::IAM::Policy").items():
        if not logical_id.startswith(role_prefix):
            continue
        for statement in policy["Properties"]["PolicyDocument"]["Statement"]:
            actions = statement["Action"] if isinstance(statement["Action"], list) else [statement["Action"]]
            resources = statement["Resource"] if isinstance(statement["Resource"], list) else [statement["Resource"]]
            for action in (a for a in actions if a.startswith("ssm:")):
                for resource in resources:
                    parts = resource["Fn::Join"][1]
                    refs = [p["Ref"] for p in parts if isinstance(p, dict) and not p["Ref"].startswith("AWS::")]
                    # パラメータ名の参照が無い ARN（/slack* のような広い指定）は許さない
                    assert len(refs) == 1, parts
                    assert parts[-1] == ("/*" if refs == ["SlackInstallationParamPrefix"] else {"Ref": refs[0]})
                    permissions.setdefault(action, set()).add(refs[0])
    return permissions


def test_ssm_permissions_match_what_the_code_uses():
    """各 Lambda の SSM 権限が、コードの読み書きするパラメータだけであることを確認 (A-14)"""
    get, put = "ssm:GetParameter", "ssm:PutParameter"
    installation, signing = "SlackInstallationParamPrefix", "SlackSigningSecretParamName"
    openai, notion = "OpenAIApiKeyParamName", "NotionApiKeyParamName"
    allowlist = "OAuthAllowedTeamIdsParamName"

    assert _ssm_permissions("LambdaAAppInspect") == {get: {installation, signing, openai, notion}}
    assert _ssm_permissions("LambdaBAppAlert") == {get: {installation, signing, notion}}
    assert _ssm_permissions("LambdaCSlackOAuth") == {
        get: {"SlackClientIdParamName", "SlackClientSecretParamName", "OAuthStateSecretParamName", allowlist},
        put: {installation},
    }
    assert _ssm_permissions("LambdaDAppRemind") == {get: {installation, notion}}
    assert _ssm_permissions("LambdaEAppBatch") == {get: {installation, openai, notion}}
    assert _ssm_permissions("LambdaFAppAdmin") == {get: {allowlist}, put: {allowlist}}


def test_ssm_env_vars_are_all_readable():
    """環境変数で渡す SSM パラメータ名を、その Lambda が読めることを確認（権限の削りすぎを防ぐ）"""
    for app_name, role_prefix in {
        "app_inspect": "LambdaAAppInspect", "app_alert": "LambdaBAppAlert", "app_oauth": "LambdaCSlackOAuth",
        "app_remind": "LambdaDAppRemind", "app_batch": "LambdaEAppBatch", "app_admin": "LambdaFAppAdmin",
    }.items():
        names = {v["Ref"] for k, v in _lambda_environment(app_name).items() if k.endswith("_PARAM_NAME")}
        assert names <= _ssm_permissions(role_prefix)["ssm:GetParameter"], app_name
