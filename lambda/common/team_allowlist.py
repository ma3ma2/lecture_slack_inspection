"""インストールを許可する team_id のリスト（SSM の値）の読み書き形式

値はカンマ区切り（"T111,T222"）か JSON 配列（'["T111","T222"]'）。
"""

import json


def _is_json(raw: str) -> bool:
    return raw.strip().startswith("[")


def parse_team_ids(raw: str) -> set[str]:
    """
    許可リストの値を team_id の集合にする。空なら空集合。
    JSON 配列として壊れている場合は、空や別の値と取り違えないよう ValueError を送出する。
    """
    if not _is_json(raw):
        return {x.strip() for x in raw.split(",") if x.strip()}

    try:
        values = json.loads(raw)
    except ValueError:
        raise ValueError("Team allowlist is not a valid JSON array") from None
    if not all(isinstance(x, str) for x in values):
        raise ValueError("Team allowlist contains a non-string entry")
    return {x.strip() for x in values if x.strip()}


def add_team_id(raw: str, team_id: str) -> str:
    """team_id を加えた許可リストの値を、元の形式（カンマ区切り / JSON 配列）のまま返す"""
    team_ids = sorted(parse_team_ids(raw) | {team_id})
    return json.dumps(team_ids) if _is_json(raw) else ",".join(team_ids)
