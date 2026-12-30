import boto3
import os

_ssm = boto3.client("ssm")
# 期限の無いキャッシュ。SSM の値を変えても、この実行環境が終わるまで古い値を返す
# （対処は docs/aws_architecture.md の「値を変えたとき」）
_secrets_cache = {}


class ParameterStoreError(Exception):
    """
    SSM Parameter Store の読み書きの失敗。
    元の例外の文言には保存しようとした値が入りうるので、エラーコードだけを持たせる。
    """

    def __init__(self, operation: str, cause: Exception | None = None):
        reason = "parameter name is not configured"
        if cause is not None:
            response = getattr(cause, "response", None) or {}
            reason = response.get("Error", {}).get("Code") or type(cause).__name__
        super().__init__(f"SSM {operation} failed: {reason}")


def get_parameter_by_name(param_name: str, with_decryption: bool = True) -> str:
    """
    SSM Parameter Storeからパラメータ名で値を取得する
    """
    if not param_name:
        return ""
    cache_key = f"{param_name}:{with_decryption}"
    if cache_key in _secrets_cache:
        return _secrets_cache[cache_key]
    
    try:
        resp = _ssm.get_parameter(Name=param_name, WithDecryption=with_decryption)
        value = resp.get("Parameter", {}).get("Value", "")
        _secrets_cache[cache_key] = value
        return value
    except Exception as e:
        print(f"Failed to fetch parameter {param_name}: {e}")
        return ""
    
def get_parameter_by_name_no_cache(param_name: str, with_decryption: bool = True) -> str:
    """
    キャッシュを使用せずにSSM Parameter Storeからパラメータ名で値を取得する

    読み取りの失敗と「値が空」を呼び出し側が区別できるよう、失敗時は空文字を返さず
    ParameterStoreError を送出する（パラメータが存在しない場合も失敗として扱う）。
    """
    if not param_name:
        raise ParameterStoreError("get_parameter")
    try:
        resp = _ssm.get_parameter(Name=param_name, WithDecryption=with_decryption)
        return resp["Parameter"]["Value"]
    except Exception as e:
        raise ParameterStoreError("get_parameter", e) from None

def get_secret(secret_name_env_key: str) -> str:
    """
    環境変数(Key)からパラメータ名を取得し、SSM Parameter Storeから値を取得する
    """
    # 環境変数には "SLACK_BOT_TOKEN_PARAM_NAME" のようにパラメータ名が入っている想定
    param_name = os.getenv(secret_name_env_key)
    if not param_name:
        return ""
    
    return get_parameter_by_name(param_name, with_decryption=True)

def get_secret_no_cache(secret_name_env_key: str) -> str:
    """
    キャッシュを使用せずに環境変数(Key)からパラメータ名を取得し、SSM Parameter Storeから値を取得する
    失敗時は ParameterStoreError を送出する
    """
    return get_parameter_by_name_no_cache(os.getenv(secret_name_env_key, ""), with_decryption=True)

def put_secure_parameter(param_name:str, value:str) -> None:
    """
    SSM Parameter StoreにSecureStringとしてパラメータを保存する
    失敗時は ParameterStoreError を送出する（保存できていないのに完了と扱わせないため）
    """
    try:
        _ssm.put_parameter(
            Name=param_name,
            Value=value,
            Type="SecureString",
            Overwrite=True
        )
    except Exception as e:
        raise ParameterStoreError("put_parameter", e) from None
    _secrets_cache.clear()
    print(f"Parameter {param_name} has been stored successfully.")


