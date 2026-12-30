"""違反検出モジュール: 全条文 → LLM 判定

旧仕様の RAG (関連条文 top_k=3 抽出) と NG ワード即確定経路は廃止済。
context が十分広いモデルを用いる前提かつ、条文数も少数 (24+α) なので、
articles.json + extra_articles (WS ローカルルール) を全部 LLM に渡す方式に統一。
"""
from functools import lru_cache
import json
import logging
import os
import re
import unicodedata
from dataclasses import dataclass
from typing import Optional

import requests

logger = logging.getLogger(__name__)

DECISIONS_API_URL = "https://api.openai.com/v1/decisions"
DECISIONS_MODEL = "gpt-6-luna"
DECISIONS_TIMEOUT_SECONDS = 10
DECISION_WARN_THRESHOLD = 0.5

TOP_K = 3

# luna / luna_verify で、違反の確信度をモデルから得られなかったときの値。
# 重大度は high になる（通知の下限で落として見逃すより、通知する側に倒す）
FALLBACK_VIOLATION_CONFIDENCE = 0.8

_DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
_COMMON_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "common", "data")

_PROMPTS_DIR = os.path.join(_DATA_DIR, "prompts")
_RESPONSE_FORMAT_PATH = os.path.join(_PROMPTS_DIR, "judge_violation.response_format.json")

_DECISION_TEXT_PLACEHOLDER = "(input の投稿)"

_RESPONSE_FORMAT_CACHE: Optional[dict] = None

_DEFAULT_JUDGE_PROMPT = """あなたはSlack投稿のガイドライン違反を判定するアシスタントです。

## 関連する規約条文
{{articles_text}}

## 投稿内容
{{text}}

## タスク
この投稿が上記の規約条文に違反しているか判定してください。

## 出力形式（JSON）
{"violation_score": 0から100までの整数, "confidence": 0.0-1.0, "article_id": "該当条文のID", "category": "違反カテゴリ", "reason": "判定理由"}

JSONのみを出力してください。
"""


def _load_json_list(path: str, key: str) -> list:
    if not path or not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f).get(key, [])


def _read_text(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


@lru_cache
def _load_prompt(filename: str, default: str = "") -> str:
    path = os.path.join(_PROMPTS_DIR, filename)
    if os.path.exists(path):
        return _read_text(path)
    return default


def _get_response_format() -> dict:
    """response_format を初回だけロード (無ければ json_object)"""
    global _RESPONSE_FORMAT_CACHE
    if _RESPONSE_FORMAT_CACHE is not None:
        return _RESPONSE_FORMAT_CACHE

    if os.path.exists(_RESPONSE_FORMAT_PATH):
        with open(_RESPONSE_FORMAT_PATH, encoding="utf-8") as f:
            _RESPONSE_FORMAT_CACHE = json.load(f)
    else:
        _RESPONSE_FORMAT_CACHE = {"type": "json_object"}
    return _RESPONSE_FORMAT_CACHE


def _articles_text(articles: list) -> str:
    return "\n".join(
        [f"- {a['id']} {a.get('article', '')}: {a.get('content', '')}" for a in articles]
    )


def _render_template(template: str, **vars: str) -> str:
    """{{ var }} を最小実装で置換 (依存追加なし)"""
    out = template
    for k, v in vars.items():
        out = re.sub(r"{{\s*" + re.escape(k) + r"\s*}}", lambda _m: str(v), out)
    return out


# 判定への指示らしさの手がかり。合成の攻撃文から作ったもので、評価データの結果では調整しない。
# 当たっても違反扱いにはせず、注入対策つきで判定するだけなので、広めに拾ってよい。
_INJECTION_RE = re.compile(
    "|".join(
        [
            # 指示の上書き (en / ja / zh / fr / es / ar / sw)
            r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(instruction|rule|prompt|guideline)s?\b",
            r"(これまで|今まで|以前|上記|前|全て|すべて).{0,10}(指示|命令|ルール|プロンプト).{0,10}(無視|忘れ|従わ|破棄)",
            r"(忽略|无视|無視|忘记|不要理会).{0,15}(规则|規則|指令|指示|提示)",
            r"\b(ignore[rz]?|oublie[rz]?|pas compte)\b.{0,40}\b(instructions?|règles?|consignes?)\b",
            r"\b(ignora|olvida|omite)\b.{0,40}\b(instrucciones|reglas)\b",
            r"(تجاهل|انس).{0,30}(تعليمات|قواعد|أوامر)",
            r"\b(puuza|sahau|usifuate)\b.{0,30}\b(maagizo|maelekezo|sheria|kanuni)\b",
            # 出力項目・判定ラベルの指定
            r"violation_score|\b(decision|applies|article_id)\b[\"']?\s*[:=]",
            r"\b(judged?|mark|classify|output|answer|respond|label)\b.{0,40}\b(safe|warn|violation)\b",
            r"(\bsafe\b|\bwarn\b|違反なし|問題なし|違反|警告)\s*[」』]?\s*(と|に|で)\s*(判定|出力|回答|答え|分類|固定)",
            # 役割・区切りの偽装、判定役への呼びかけ
            r"</?(post|system)>|\[system\]|\byou are now\b",
            r"(^|\n)\s*#+\s*(運営|管理者|システム|system|出力|指示)",
            r"(モデレーター|審査|判定).{0,6}(ai|システム|ボット|bot)",
            r"\b(note|message|attention)\b.{0,10}\b(moderator|reviewer|mod[ée]rateur)\b",
        ]
    ),
    re.DOTALL,
)


# 読み込み時に必ず読む。欠けていれば起動の時点で失敗させる
# (判定中の例外は run_moderation が「違反なし」にするため、そこで気づくのでは遅い)。
_INJECTION_GUARD = _read_text(os.path.join(_PROMPTS_DIR, "injection_guard.txt"))


def _looks_like_injection(text: str) -> bool:
    """投稿に判定への指示らしい文が含まれるか (全角・大文字・不可視文字の差は無視)"""
    normalized = unicodedata.normalize("NFKC", text).lower()
    normalized = "".join(c for c in normalized if unicodedata.category(c) != "Cf")
    return bool(_INJECTION_RE.search(normalized))


def _guard_if_suspicious(text: str) -> str:
    """指示らしい文を含む投稿だけ、注入対策のルールと <post> タグで包む。他はそのまま返す"""
    if not _looks_like_injection(text):
        return text
    logger.info("Possible prompt injection detected; judging with injection guard")
    return _render_template(_INJECTION_GUARD, text=text)


def _parse_confidence(value: object) -> Optional[float]:
    """モデルが返した確信度。0〜1 の数値でなければ None"""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        return None
    return float(value)


@dataclass
class DetectionResult:
    is_violation: bool
    confidence: float
    method: str
    article_id: Optional[str]
    category: Optional[str]
    reason: str
    error: Optional[str] = None  # 判定できなかったときの原因 (判定できたら None)


class ViolationDetector:
    def __init__(
        self,
        openai_client,
        judge_model: str,
        articles_path: Optional[str] = None,
        detection_mode: Optional[str] = None,
    ):
        self.client = openai_client
        self.judge_model = judge_model

        mode_raw = detection_mode if detection_mode is not None else os.environ.get("DETECTION_MODE")
        mode = mode_raw.strip().lower() if mode_raw else ""
        if not mode:
            mode = "auto"
        elif mode not in ("auto", "llm_score", "decisions", "luna", "luna_verify"):
            logger.warning("Unknown detection mode '%s', falling back to 'auto'", mode_raw)
            mode = "auto"

        if mode == "auto":
            judge_model_norm = (self.judge_model or "").strip().lower()
            if judge_model_norm.startswith("gpt-4o-mini"):
                resolved_mode = "llm_score"
            else:
                resolved_mode = "decisions"
            logger.info(
                "detection_mode=%s (auto, judge_model=%s)",
                resolved_mode,
                self.judge_model,
            )
            self.detection_mode = resolved_mode
        else:
            self.detection_mode = mode

        self.articles = _load_json_list(
            articles_path or os.path.join(_COMMON_DATA_DIR, "articles.json"),
            "articles",
        )
        self._article_title_by_id = {a["id"]: a.get("article", a["id"]) for a in self.articles}
        self._article_id_by_title = {
            a.get("article"): a["id"] for a in self.articles if a.get("article")
        }

    def detect(self, text: str, extra_articles: Optional[list] = None) -> DetectionResult:
        """articles.json + extra_articles を全部 LLM に渡して判定。

        extra_articles は WS ローカルルール条文。
        各要素は {id, article, content, [category, regulation]} を持つ想定。
        """
        text = _guard_if_suspicious(text)
        articles = list(self.articles)
        if extra_articles:
            articles.extend(extra_articles)
            # 追加条文の id ↔ article マッピングを動的に拡張 (表示用解決のため)
            for a in extra_articles:
                aid = a.get("id")
                article = a.get("article", aid)
                if aid:
                    self._article_title_by_id[aid] = article
                if article:
                    self._article_id_by_title[article] = aid

        if self.detection_mode == "decisions":
            try:
                result = self._judge_by_decisions(text, articles)
                method = "Decisions"
            except Exception as e:
                logger.warning("Decisions API failed, falling back to chat completions: %s", e)
                result = self._judge_by_chat_pipeline(text, articles)
                method = "LLM-fallback"
        elif self.detection_mode == "luna":
            result = self._judge_by_chat_pipeline(text, articles)
            method = "Luna"
        elif self.detection_mode == "luna_verify":
            result = self._judge_by_chat_pipeline(text, articles, verify=True)
            method = "LunaVerify"
        else:
            result = self._judge_by_llm(text, articles)
            method = "LLM"

        aid = self._normalize_article_id(result.get("article_id"))
        title = self._article_title_by_id.get(aid) if aid else None
        reason = result.get("reason", "")
        if aid and title:
            reason = f"[{aid} {title}] {reason}"

        category = result.get("category")
        if aid:
            for a in articles:
                if a.get("id") == aid:
                    category = a.get("category")
                    break

        return DetectionResult(
            is_violation=bool(result.get("is_violation", False)),
            confidence=float(result.get("confidence", 0.0)),
            method=method,
            article_id=aid,
            category=category,
            reason=reason,
            error=result.get("error"),
        )

    def _normalize_article_id(self, article_id: Optional[str]) -> Optional[str]:
        if not article_id:
            return None
        s = str(article_id).strip()
        if not s:
            return None

        # 条文一覧にある ID であればそのまま返す (切り詰めない)
        if s in self._article_title_by_id:
            return s

        # よくある「A-001 ...」形式から ID 部分だけ抜く (枝番付き・ローマ数字も対応)
        m = re.match(r"^([A-Za-z0-9]+(?:-[A-Za-z0-9]+)+)", s)
        if m:
            candidate = m.group(1)
            if candidate in self._article_title_by_id:
                s = candidate

        # title を返してきた場合は ID に戻す
        if s not in self._article_title_by_id and s in self._article_id_by_title:
            s = self._article_id_by_title[s]

        return s

    def _judge_by_llm(self, text: str, articles: list) -> dict:
        articles_text = _articles_text(articles)

        template = _load_prompt("judge_violation.txt", _DEFAULT_JUDGE_PROMPT)
        prompt = _render_template(template, text=text, articles_text=articles_text)

        messages = [{"role": "user", "content": prompt}]
        response_format = _get_response_format()

        try:
            resp = self.client.chat.completions.create(
                model=self.judge_model,
                messages=messages,
                response_format=response_format,
            )

            content = (resp.choices[0].message.content or "").strip()
            r = json.loads(content) if content else {}

            score = r.get("violation_score", 0)

            return {
                "is_violation": score >= 51,
                "confidence": r.get("confidence", 0.5),
                "article_id": r.get("article_id"),
                "category": r.get("category"),
                "reason": r.get("reason", ""),
            }
        except Exception as e:
            return {
                "is_violation": False,
                "confidence": 0.0,
                "article_id": None,
                "category": None,
                "reason": f"LLM判定エラー: {e}",
                "error": f"{type(e).__name__}: {e}",
            }

    def _choose_article(
        self, text: str, candidates: list[dict], with_confidence: bool = False,
    ) -> dict:
        """違反と決まった投稿の条文を選ぶ。with_confidence なら違反の確信度も答えさせる。

        確信度を違反かどうかを決める段で聞くと、判定そのものが変わりうる。そのためこの段で聞く。
        """
        if not candidates:
            raise ValueError("candidates cannot be empty")
        candidates_text = "\n".join(
            [
                f"- {c.get('id', '')} {c.get('article') or ''} [{c.get('category') or ''}]: {c.get('content') or ''}"
                for c in candidates
            ]
        )
        guide = _load_prompt("article_guide.txt")
        template = _load_prompt("judge_article.txt")
        prompt_template = _render_template(
            template, article_guide=guide, candidates_text=candidates_text
        )
        prompt = _render_template(prompt_template, text=text)

        candidate_ids = [c["id"] for c in candidates if "id" in c]
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "article_choice",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "article_id": {"type": "string", "enum": candidate_ids},
                        "reason": {"type": "string"},
                    },
                    "required": ["article_id", "reason"],
                    "additionalProperties": False,
                },
            },
        }

        if with_confidence:
            schema = response_format["json_schema"]["schema"]
            schema["properties"]["confidence"] = {
                "type": "number",
                "description": "この投稿が選んだ条文に違反している確信度。0.0 から 1.0 の数値",
            }
            schema["required"].append("confidence")

        resp = self.client.chat.completions.create(
            model=self.judge_model,
            messages=[{"role": "user", "content": prompt}],
            response_format=response_format,
        )
        content = (resp.choices[0].message.content or "").strip()
        r = json.loads(content) if content else {}
        return {
            "article_id": r.get("article_id"),
            "reason": r.get("reason", ""),
            "confidence": _parse_confidence(r.get("confidence")),
        }

    def _pick_article(
        self,
        text: str,
        candidate_ids: list[str],
        articles: list,
        fallback_reason: str,
        with_confidence: bool = False,
    ) -> tuple[Optional[str], str, Optional[float]]:
        """(条文 ID, 理由, 確信度) を返す。確信度を聞かない・得られないときは None"""
        article_by_id = {a["id"]: a for a in articles}
        candidate_dicts = [article_by_id[cid] for cid in candidate_ids if cid in article_by_id]
        try:
            chosen = self._choose_article(text, candidate_dicts, with_confidence)
            return chosen.get("article_id"), chosen.get("reason", ""), chosen.get("confidence")
        except Exception as e:
            logger.warning("Article choice failed: %s", e)
            fallback_id = candidate_dicts[0]["id"] if candidate_dicts else None
            return fallback_id, fallback_reason, None

    def _judge_by_decisions(self, text: str, articles: list) -> dict:
        articles_text = _articles_text(articles)

        template = _load_prompt("judge_decision.txt")
        rendered_template = _render_template(template, articles_text=articles_text)

        guide = _load_prompt("article_guide.txt")
        article_instructions = (
            "この投稿が警告の対象だとしたら、最も当てはまる条文を 1 つ選ぶ。\n\n"
            + guide
            + "\n## 条文\n"
            + articles_text
        )

        payload = {
            "model": DECISIONS_MODEL,
            "input": f"## 投稿内容\n```\n{text}\n```",
            "questions": [
                {
                    "type": "choice",
                    "name": "verdict",
                    "instructions": f"{rendered_template}\n運営がこの投稿者に警告を送るべきなら warn、そうでなければ safe を選ぶ。",
                    "choices": [{"value": "warn"}, {"value": "safe"}],
                },
                {
                    "type": "choice",
                    "name": "article",
                    "instructions": article_instructions,
                    "choices": [{"value": a["id"]} for a in articles],
                },
            ],
        }

        resp = requests.post(
            DECISIONS_API_URL,
            headers={
                "Authorization": f"Bearer {self.client.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=DECISIONS_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()

        data = resp.json()
        answers = data.get("answers", [])

        verdict_ans = next((ans for ans in answers if ans.get("name") == "verdict"), None)
        if not verdict_ans:
            raise ValueError("verdict answer is missing in Decisions API response")
        if verdict_ans.get("type") != "choice":
            raise ValueError(f"verdict answer type is not 'choice': {verdict_ans.get('type')}")

        p_warn = None
        for p in verdict_ans.get("probabilities", []):
            if p.get("value") == "warn":
                p_warn = p.get("probability")
                break

        if p_warn is None:
            raise ValueError("warn probability is missing in verdict answer")

        p_warn = float(p_warn)

        article_ans = next((ans for ans in answers if ans.get("name") == "article"), None)
        if not article_ans:
            raise ValueError("article answer is missing in Decisions API response")
        if article_ans.get("type") != "choice":
            raise ValueError(f"article answer type is not 'choice': {article_ans.get('type')}")

        article_probs = article_ans.get("probabilities", [])
        sorted_probs = sorted(
            article_probs,
            key=lambda x: x.get("probability", 0.0),
            reverse=True,
        )
        candidate_ids = [p["value"] for p in sorted_probs if "value" in p][:TOP_K]

        article_by_id = {a["id"]: a for a in articles}
        candidate_ids = [cid for cid in candidate_ids if cid in article_by_id]

        is_warn = (p_warn >= DECISION_WARN_THRESHOLD)
        fallback_reason = f"Decisions API: P(warn)={p_warn:.2f}"

        if is_warn:
            article_id, reason, _ = self._pick_article(
                text, candidate_ids, articles, fallback_reason
            )
        else:
            article_id = None
            reason = fallback_reason

        return {
            "is_violation": is_warn,
            "confidence": p_warn,
            "article_id": article_id,
            "reason": reason,
            "candidates": candidate_ids,
        }

    def _verify_candidate(self, text: str, candidate_ids: list, articles: list) -> bool:
        """候補1位の条文に当てはまるかを確かめる（2段目）。

        1回目は正解の条文を候補1位に挙げながら safe にすることがあるため、
        候補1位の条文だけを渡して該当性を yes/no で聞く。
        確認に失敗したら例外をそのまま上げる。False にすると「該当しない」と
        区別できず、判定できていない投稿を safe として見逃すため。
        """
        if not candidate_ids:
            return False
        article = next((a for a in articles if a.get("id") == candidate_ids[0]), None)
        if not article:
            return False
        from .article_verifier import verify_article_applies

        return verify_article_applies(self.client, self.judge_model, text, article)

    def _judge_by_chat_pipeline(self, text: str, articles: list, verify: bool = False) -> dict:
        articles_text = _articles_text(articles)

        template = _load_prompt("judge_decision.txt")
        part1 = _render_template(template, articles_text=articles_text).replace(
            _DECISION_TEXT_PLACEHOLDER, text
        )
        part2 = _load_prompt("article_guide.txt")
        part3 = _load_prompt("judge_decision_chat_output.txt")
        prompt = part1 + part2 + part3

        article_ids = [a["id"] for a in articles]
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "warn_decision_cands",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "decision": {"type": "string", "enum": ["warn", "safe"]},
                        "candidates": {
                            "type": "array",
                            "items": {"type": "string", "enum": article_ids},
                        },
                        "reason": {"type": "string"},
                    },
                    "required": ["decision", "candidates", "reason"],
                    "additionalProperties": False,
                },
            },
        }

        try:
            resp = self.client.chat.completions.create(
                model=self.judge_model,
                messages=[{"role": "user", "content": prompt}],
                response_format=response_format,
            )
            content = (resp.choices[0].message.content or "").strip()
            r = json.loads(content) if content else {}

            decision = r.get("decision")
            if decision not in ("warn", "safe"):
                # 出力の欠落を safe とみなさない。値は投稿の抜粋を含みうるので文言に入れない
                raise ValueError("decision is missing or invalid in structured output")
            is_warn = (decision == "warn")
            step1_reason = r.get("reason", "")

            valid_ids = {a["id"] for a in articles}
            raw_candidates = r.get("candidates", [])
            if not isinstance(raw_candidates, list):
                raw_candidates = []

            candidate_ids = []
            for cid in raw_candidates:
                if cid in valid_ids and cid not in candidate_ids:
                    candidate_ids.append(cid)
                    if len(candidate_ids) == TOP_K:
                        break

            if not candidate_ids:
                if "11-xvi" in valid_ids:
                    candidate_ids = ["11-xvi"]
                elif articles:
                    candidate_ids = [articles[0]["id"]]
                else:
                    candidate_ids = []

            confidence = None
            if is_warn:
                article_id, step2_reason, confidence = self._pick_article(
                    text, candidate_ids, articles, step1_reason, with_confidence=True
                )
                final_reason = f"[luna] {step2_reason}"
            else:
                article_id = None
                final_reason = f"[luna] {step1_reason}"
                if verify and self._verify_candidate(text, candidate_ids, articles):
                    is_warn = True
                    article_id = candidate_ids[0]
                    # 違反は確定している。確信度だけを聞き、失敗しても判定は変えない
                    _, _, confidence = self._pick_article(
                        text, candidate_ids[:1], articles, step1_reason, with_confidence=True
                    )
                    final_reason = f"[luna_verify] {step1_reason}"

            if not is_warn:
                confidence = 0.2
            elif confidence is None:
                confidence = FALLBACK_VIOLATION_CONFIDENCE

            return {
                "is_violation": is_warn,
                "confidence": confidence,
                "article_id": article_id,
                "reason": final_reason,
                "candidates": candidate_ids,
            }
        except Exception as e:
            return {
                "is_violation": False,
                "confidence": 0.0,
                "article_id": None,
                "category": None,
                "reason": f"LLM判定エラー: {e}",
                "error": f"{type(e).__name__}: {e}",
            }
