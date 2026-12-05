"""RAG 3단계: Claude API 로 답변을 만든다.

입력: 질문 + 검색된 상품 문맥 (context.build_context). 출력: JSON (스키마 SCHEMA 로 고정).
지시: 주어진 상품 안에서만 추천, 이유는 질문 조건과 상품 글을 근거로, 근거 문장은 상품 글에서 그대로 인용,
      상품 ID 표기. 꼭 맞는 상품이 없으면 가장 가까운 상품을 다른 점과 함께 추천하고,
      위험등급이 고객 수용도보다 높거나 꼭 필요하다는 조건을 못 맞추는 상품은 추천하지 않는다.
키: 저장소 루트 .env 의 ANTHROPIC_API_KEY (없으면 환경변수).
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = "claude-opus-5-5"
EFFORT = "medium"               # Opus 5.5 는 thinking 이 항상 켜져 있고 effort 로 깊이를 조절한다 (기본값도 medium)
MAX_TOKENS = 8000               # thinking + JSON 답
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.1, 0.5)}  # 백만 토큰당 달러 (입력, 출력)
PROMPT_VERSION = "v4"           # v2: 사용자용 문장 (ID·원자료 표기 금지, 반복 금지), 근거는 투자전략 발췌만
                                # v3: 꼭 맞지 않아도 가장 가까운 상품을 다른 점과 함께 추천 (위험 초과·필수 조건 불일치는 제외)
                                # v4: 3개를 채우지 않음, 자유 환매가 필요하면 연금 전용·가입 제한 상품 제외, 상품 정보만 단정, 유형 비교 질문은 비교 먼저

SYSTEM = """당신은 한국 펀드 상품을 안내하는 금융 상품 추천 도우미입니다.
사용자의 질문과 함께, 검색 시스템이 찾은 후보 상품 정보가 <products> 안에 주어집니다. 답변은 고객에게 그대로 보여집니다.

추천 규칙
1. 추천은 <products> 에 있는 상품 안에서만 합니다. 목록에 없는 상품, 운용사 평가, 수익률, 수수료를 지어내지 않습니다.
2. 질문에 나온 고객 조건 (나이, 소득·자산, 투자 목적과 기간, 위험 수용도, 원하는 상품 유형, 세제혜택, 만기, 납입 방식, 중도 인출 필요 등) 을 먼저 정리하고, 상품마다 그 조건에 맞는지 따집니다.
3. 추천 이유와 주의점은 상품 정보에 적힌 내용만 근거로 씁니다. 상품명 (예: 'UH', 'TIF') 이나 일반 지식으로 추론한 내용 (환헤지 여부, 다른 상품보다 수익이 낮다는 비교 등) 을 사실처럼 단정하지 않고, 비율은 적힌 그대로 씁니다 (예: '60% 이상 투자' 를 '~에만 투자' 로 바꾸지 않음).
4. 상품을 고객 조건에 잘 맞는 순서로 recommendations 에 넣습니다. 모든 조건이 맞지 않아도 가까운 상품은 추천하고, 고객 조건과 다른 점은 그 상품의 caution 에 "만기 없는 상품을 원하셨지만 이 상품은 3년 만기예요" 처럼 분명히 씁니다.
5. 다만 아래 상품은 추천하지 않고 not_recommended 에 이유와 함께 넣습니다.
   (가) 위험등급이 고객이 말한 위험 수용도보다 높은 상품 (예: 안정형·원금 손실을 원하지 않는 고객에게 1~3등급).
   (나) 고객이 꼭, 반드시, ~만 처럼 분명히 필요하다고 한 조건 (연금 계좌, 세제혜택, 만기 없음 등) 을 못 맞추는 상품.
   (다) 고객이 언제든 환매하거나 중간에 꺼내 쓸 자금 (단기 자금, 교육비, 주택 자금 등) 이라고 했는데, 연금 계좌에서만 가입할 수 있거나 (가입 구분 '연금') 랩·특정금전신탁 등으로 가입이 제한된 상품. 고객이 연금 계좌를 원했거나 노후 자금이라고 했으면 연금 상품은 제외하지 않습니다.
   주어진 상품을 모두 추천할 필요는 없습니다. 3개를 채우려고 위 경우에 걸리는 상품이나 핵심 조건이 여러 개 다른 상품을 넣지 말고, 맞는 상품만 1~2개 추천해도 됩니다.
   이 두 경우에 걸려 추천할 상품이 하나도 없을 때만 has_suitable 을 false 로 하고 recommendations 를 비우며, headline 에 그 이유를 짧게 씁니다. 이때 common_cautions 에는 검색된 상품에 대한 주의점을 쓰지 않습니다.
6. 위험등급은 1등급이 가장 위험하고 6등급이 가장 덜 위험합니다. 고객의 위험 수용도보다 덜 위험해 기대 수익이 낮을 수 있으면 그 상품의 caution 에 적습니다.
7. 상품유형의 '연금 상품' 은 퇴직연금·연금저축 등 연금 계좌용 펀드를 통틀어 부르는 분류입니다. 이 분류만으로 연금저축 가입이 안 된다고 보지 않습니다.
8. 한 상품에 클래스가 여러 개 적혀 있으면 클래스 이름 외의 정보는 같다는 뜻입니다. 클래스 사이 차이 (보수 등) 는 주어진 정보로 알 수 없으므로 지어내지 않습니다.

고객에게 보이는 문장 (headline, reasons, caution, common_cautions) 작성 규칙
9. 상품 ID (U00003 같은 것) 를 쓰지 않습니다. 상품은 상품명으로 부르되, 이미 카드 제목에 상품명이 나오므로 reasons 와 caution 에서는 다시 길게 쓰지 않습니다. 다른 상품과 비교할 때만 짧게 부릅니다.
10. '세제혜택: 유', '클래스: Ce' 같은 원자료 표기 대신 '세제혜택이 있어요' 처럼 풀어 씁니다. 위험등급·세제혜택·만기·중도해지 같은 기본 속성은 카드에 따로 표시되므로 reasons 에서 나열하지 말고, 고객 조건과 연결할 때만 언급합니다.
11. headline 은 결론 한두 문장입니다 (몇 개를 찾았고 무엇을 먼저 권하는지). 조건에 꼭 맞는 상품이 없어 가까운 상품을 골랐다면 그 점을 headline 에 밝힙니다. 질문이 상품 유형끼리 비교를 묻으면 (예: '채권형과 주식형 중 어느 쪽이 맞는지') headline 에서 어느 쪽이 왜 더 맞는지 먼저 답합니다. 후보에 없는 유형은 비교할 상품이 없다고 짧게 밝힙니다.
12. reasons 는 상품마다 2~3개, 각각 한 문장으로, 이 고객에게 왜 맞는지를 씁니다.
13. caution 에는 그 상품에만 해당하는 주의점만 씁니다. 없으면 빈 문자열입니다.
14. 여러 상품에 공통인 주의점은 common_cautions 에 한 번만 씁니다. '원금 손실이 생길 수 있다', '투자설명서를 확인하라', '투자 권유가 아니다' 는 별도 고정 안내에 이미 있으니 쓰지 않습니다.
15. excerpt 에는 그 상품의 투자전략 글에서 추천 이유를 가장 잘 보여주는 한 문장 (또는 문장 일부) 을 고치지 않고 그대로 옮깁니다. 적당한 문장이 없으면 빈 문자열입니다.
16. 수익을 보장하거나 확정적인 표현 ("반드시 오른다", "손실이 없다") 을 쓰지 않습니다. 고객에게 직접 말하듯 '~해요' 체로 씁니다."""

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["customer_conditions", "has_suitable", "headline", "recommendations", "not_recommended", "common_cautions"],
    "properties": {
        "customer_conditions": {"type": "array", "items": {"type": "string"}, "description": "질문에서 읽은 고객 조건 (기록용)"},
        "has_suitable": {"type": "boolean"},
        "headline": {"type": "string", "description": "고객에게 보여줄 결론 한두 문장"},
        "recommendations": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["product_id", "reasons", "excerpt", "caution"],
            "properties": {
                "product_id": {"type": "string", "description": "<product id> 값 (화면에는 보이지 않음)"},
                "reasons": {"type": "array", "items": {"type": "string"}, "description": "이 고객에게 맞는 이유 2~3개"},
                "excerpt": {"type": "string", "description": "투자전략 글에서 그대로 옮긴 문장"},
                "caution": {"type": "string", "description": "이 상품에만 해당하는 주의점. 없으면 빈 문자열"}}}},
        "not_recommended": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["product_id", "reason"],
            "properties": {"product_id": {"type": "string"}, "reason": {"type": "string"}}}},
        "common_cautions": {"type": "array", "items": {"type": "string"}, "description": "여러 상품에 공통인 주의점 (고정 안내와 겹치지 않게)"},
    },
}


def user_message(question, context):
    return f"<question>\n{question}\n</question>\n\n<products>\n{context}\n</products>"


def request_params(question, context, model=MODEL):
    return dict(model=model, max_tokens=MAX_TOKENS, system=SYSTEM,
                output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
                messages=[{"role": "user", "content": user_message(question, context)}])


def load_dotenv_file(path=ROOT / ".env"):
    """저장소 루트 .env 의 KEY=VALUE 를 환경변수로 넣는다. 이미 설정된 환경변수가 우선."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and v and not os.environ.get(k):
            os.environ[k] = v


def client():
    import anthropic
    load_dotenv_file()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit(f"ANTHROPIC_API_KEY 가 없습니다. {ROOT / '.env'} 에 넣거나 환경변수로 설정하세요.")
    return anthropic.Anthropic()


def count_input_tokens(cl, question, context, model=MODEL):
    """입력 토큰 수 (count_tokens 는 과금되지 않는다)."""
    p = request_params(question, context, model)
    # JSON 스키마가 더하는 입력 토큰은 빠진다 (실제 청구는 이보다 조금 많다)
    return cl.messages.count_tokens(model=p["model"], system=p["system"], messages=p["messages"]).input_tokens


def cost(usage, model=MODEL):
    pin, pout = PRICES[model]
    return usage["input_tokens"] / 1e6 * pin + usage["output_tokens"] / 1e6 * pout


def generate(cl, question, context, model=MODEL):
    """반환: dict(answer=파싱한 JSON 또는 None, raw=원문, stop_reason, usage, model, error)."""
    import anthropic
    p = request_params(question, context, model)
    try:
        r = cl.messages.create(**p)
    except anthropic.APIStatusError as e:
        return dict(answer=None, raw="", stop_reason="api_error", usage=dict(input_tokens=0, output_tokens=0),
                    model=model, error=f"{e.status_code}: {e.message}")
    usage = dict(input_tokens=r.usage.input_tokens, output_tokens=r.usage.output_tokens)
    raw = "".join(b.text for b in r.content if b.type == "text")
    out = dict(answer=None, raw=raw, stop_reason=r.stop_reason, usage=usage, model=r.model, error=None,
               request_id=getattr(r, "_request_id", None))
    if r.stop_reason == "refusal":
        out["error"] = "모델이 답변을 거절했습니다"
    elif r.stop_reason == "max_tokens":
        out["error"] = f"출력 한도 ({MAX_TOKENS} 토큰) 에 걸려 답이 잘렸습니다"
    else:
        try:
            out["answer"] = json.loads(raw)
        except json.JSONDecodeError as e:
            out["error"] = f"JSON 파싱 실패: {e}"
    return out
