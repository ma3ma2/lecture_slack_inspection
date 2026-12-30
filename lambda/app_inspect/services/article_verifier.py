"""候補の条文に当てはまるかを yes/no で確認する（判定パイプラインの2段目）。

判定パイプラインの1回目は、投稿を読んで decision と「当てはまりそうな条文3件」を
同時に出す。ところが実データでは、**正解の条文を候補1位に挙げながら decision=safe**
にする例が目立つ（dev の見逃し10件中9件）。条文の検索は成功していて、失敗しているのは
「選んだ条文に当てはまると認めるか」の判断だけ、という状態になる。

そこでこのモジュールは、候補1位の条文だけを渡し、**判定ではなく該当性だけ**を聞く。
「警告すべきか」を聞かないので、safe 側へ逃げる余地が無い。

出力指示の順序も要因のひとつで、1回目は decision を先に書かせているため、
safe と書き始めた後の候補はその結論に引きずられる。ここでは該当性のみを答えさせる。

呼び出し側の想定: violation_detector.ViolationDetector._verify_candidate()。
"""

from __future__ import annotations

import json
from typing import Any

# 2段目の質問文。dev 22件（見逃し10・正常12）で、
# 見逃し7件を warn に転じさせ、正常側の誤転0件だった文言をそのまま使う。
VERIFY_PROMPT = """あなたはコミュニティのモデレーター補助です。
以下の投稿が、下の**1つの条文**が禁じている行為に該当するかだけを判定してください。
「警告すべきか」は聞いていません。該当するかどうかだけ答えてください。

## 条文
- {aid} {title}: {content}

## 判定のしかた
- 投稿が、この条文の対象となる**具体的な行為**を行っている・行おうとしているなら yes
- この条文の主題に**触れているだけ**、話題として言及しているだけ、質問しているだけなら no
- 条文に書かれていない行為を勝手に補って yes にしない
- 条文に書かれていない行為を勝手に補って yes にしない
- 「〜してもいいですか」「〜は可能ですか」のような確認・相談・依頼の形になっている投稿は no
- 迷った場合は、行為が投稿の言葉として読み取れるかどうかで決める

## 投稿
{text}

## 出力
applies: "yes" または "no"
grounds: 判断の決め手を1文で（40文字以内）
"""

VERIFY_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "article_applies",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "applies": {"type": "string", "enum": ["yes", "no"]},
                "grounds": {"type": "string"},
            },
            "required": ["applies", "grounds"],
            "additionalProperties": False,
        },
    },
}


def verify_article_applies(
    client: Any,
    model: str,
    text: str,
    article: dict,
) -> bool:
    """投稿が条文の禁じる行為に該当するか。yes のときだけ True を返す。

    applies が yes / no でなければ ValueError を送出する（出力の欠落を no とみなさない）。
    例外は呼び出し側で扱う（この関数では握りつぶさない）。
    """
    prompt = VERIFY_PROMPT.format(
        aid=article.get("id", ""),
        title=article.get("article", ""),
        content=article.get("content", ""),
        text=text,
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format=VERIFY_RESPONSE_FORMAT,
    )
    content = (resp.choices[0].message.content or "").strip()
    data = json.loads(content) if content else {}
    applies = str(data.get("applies") or "").strip().lower()
    if applies not in ("yes", "no"):
        raise ValueError("applies is missing or invalid in structured output")
    return applies == "yes"
