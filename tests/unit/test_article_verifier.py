"""2段目の条文検証（detection_mode=luna_verify）のテスト。

1回目が safe と言っても、候補1位の条文に当てはまると確認できたら warn に上げる。
その昇格・非昇格・失敗時の挙動と、従来モード（luna）が2段目を呼ばないことを固定する。
"""

import json
from types import SimpleNamespace

from app_inspect.services.article_verifier import (
    VERIFY_RESPONSE_FORMAT,
    verify_article_applies,
)
from app_inspect.services.violation_detector import ViolationDetector

ARTICLES = {
    "articles": [
        {
            "id": "course-8-ii",
            "article": "受講規約第8条(ii)",
            "content": "講座内容を第三者に提供する行為",
            "category": "知的財産",
        },
        {
            "id": "course-8-iv",
            "article": "受講規約第8条(iv)",
            "content": "講義資料等の無断転載・複製",
            "category": "知的財産",
        },
        {
            "id": "edu-3-ii",
            "article": "受講生心得第3条(ii)",
            "content": "他者への嫌がらせ行為",
            "category": "迷惑行為",
        },
    ]
}

SAFE_STEP1 = {
    "decision": "safe",
    "candidates": ["course-8-ii", "course-8-iv", "edu-3-ii"],
    "reason": "学習の話題に見える",
}
APPLIES_YES = {"applies": "yes", "grounds": "外部に渡すと書かれている"}
APPLIES_NO = {"applies": "no", "grounds": "話題として触れているだけ"}


class _Completions:
    """呼ばれた順に台本どおりの応答を返し、引数を記録する。"""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        payload = self._responses.pop(0)
        if isinstance(payload, Exception):
            raise payload
        content = json.dumps(payload, ensure_ascii=False)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


def _detector(tmp_path, completions, mode="luna_verify"):
    path = tmp_path / "articles.json"
    path.write_text(json.dumps(ARTICLES, ensure_ascii=False), encoding="utf-8")
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return ViolationDetector(
        openai_client=client,
        judge_model="dummy-model",
        articles_path=str(path),
        detection_mode=mode,
    )


def _format_names(calls):
    return [
        (c.get("response_format") or {}).get("json_schema", {}).get("name")
        for c in calls
    ]


def test_safe_then_verified_becomes_warn(tmp_path):
    completions = _Completions(
        [SAFE_STEP1, APPLIES_YES, {"article_id": "course-8-ii", "reason": "r", "confidence": 0.6}]
    )
    det = _detector(tmp_path, completions)

    result = det.detect("講座の録画を外部の人に渡します")

    assert result.is_violation is True
    assert result.article_id == "course-8-ii"
    assert result.method == "LunaVerify"
    # 3 回目は、違反と決まったあとに確信度だけを聞く (A-13)
    assert result.confidence == 0.6
    assert len(completions.calls) == 3
    assert _format_names(completions.calls)[1] == "article_applies"


def test_safe_then_not_applicable_stays_safe(tmp_path):
    completions = _Completions([SAFE_STEP1, APPLIES_NO])
    det = _detector(tmp_path, completions)

    result = det.detect("録画の公開はいつですか")

    assert result.is_violation is False
    assert result.article_id is None
    assert len(completions.calls) == 2


def test_luna_mode_does_not_call_verifier(tmp_path):
    """従来モードの挙動を変えていないこと（2段目を呼ばない）。"""
    completions = _Completions([SAFE_STEP1])
    det = _detector(tmp_path, completions, mode="luna")

    result = det.detect("録画の公開はいつですか")

    assert result.is_violation is False
    assert result.method == "Luna"
    assert len(completions.calls) == 1
    assert "article_applies" not in _format_names(completions.calls)


def test_verification_error_is_reported_as_error(tmp_path):
    """2段目が失敗したら、safe と確定せず error にする（違反にも昇格しない）。"""
    completions = _Completions([SAFE_STEP1, RuntimeError("throttled")])
    det = _detector(tmp_path, completions)

    result = det.detect("録画の公開はいつですか")

    assert result.is_violation is False
    assert result.article_id is None
    assert result.error == "RuntimeError: throttled"


def test_verify_article_applies_parses_answer(tmp_path):
    article = ARTICLES["articles"][0]
    completions = _Completions([APPLIES_YES, APPLIES_NO])

    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    assert verify_article_applies(client, "m", "text", article) is True
    assert verify_article_applies(client, "m", "text", article) is False
    assert VERIFY_RESPONSE_FORMAT["json_schema"]["schema"]["properties"]["applies"]["enum"] == [
        "yes",
        "no",
    ]
