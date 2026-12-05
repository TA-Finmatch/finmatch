"""RAG 0단계: 입력 분류. 검색 전에 추천 요청인지 먼저 판단한다 (Claude Haiku 5.5).

  recommend : 금융 상품 추천 요청이고, 고객 조건이 하나 이상 있다 → 검색·답변으로 진행
  need_info : 추천을 원하지만 조건이 없어 고를 수 없다 (예: "펀드 추천해줘") → 필요한 조건을 묻는 안내
  unrelated : 인사, 잡담, 금융 상품 추천과 관계없는 말 → 이 서비스가 하는 일을 짧게 안내

분류 호출이 실패하면 막지 않고 recommend 로 보고 진행한다.
데이터셋 질문 (question_id) 은 모두 추천 질문이라 분류하지 않는다 (pipeline 이 건너뛴다).
"""
import json

import generate as gen

MODEL = "claude-haiku-5-5"
EFFORT = "low"
MAX_TOKENS = 1500
ROUTE_VERSION = "v1"

SYSTEM = """당신은 펀드 추천 서비스의 입력 분류기입니다. 사용자 입력 하나를 보고 아래 셋 중 하나로 분류합니다.

- recommend: 펀드·금융 상품 추천을 원하고, 고를 수 있는 조건이 하나 이상 있다.
  조건 예: 나이, 소득·자산, 투자 목적 (노후, 교육비 등), 투자 기간, 위험 성향 (안정형, 공격형 등), 원하는 상품 유형 (채권형, 주식형, 연금 등), 투자 지역·자산 (미국 주식 등), 세제혜택, 만기, 납입 방식, 중도 인출 필요.
- need_info: 추천을 원하지만 조건이 하나도 없어 고를 수 없다. 예: "펀드 추천해줘", "뭐 사면 돼요?"
- unrelated: 인사, 잡담, 금융 상품 추천과 관계없는 말, 또는 특정 종목 시세·뉴스처럼 이 서비스가 답할 수 없는 요청.

reply 는 recommend 가 아닐 때 고객에게 보여줄 짧은 답 (두세 문장, '~해요' 체) 입니다.
- need_info: 추천에 필요한 조건 (투자 목적, 기간, 감당할 수 있는 위험 정도, 연금 계좌·세제혜택 필요 여부 등) 을 물어봅니다.
- unrelated: 인사에는 인사로 답하고, 이 서비스는 조건을 알려주시면 맞는 펀드를 찾아 드린다고 안내합니다.
recommend 이면 reply 는 빈 문자열입니다. 애매하면 recommend 로 분류합니다 (조건이 조금이라도 있으면 recommend)."""

SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["category", "reply"],
    "properties": {
        "category": {"type": "string", "enum": ["recommend", "need_info", "unrelated"]},
        "reply": {"type": "string"},
    },
}


def classify(cl, text, model=MODEL):
    """반환: dict(category, reply, usage, cost_usd, error). 실패하면 category='recommend' (막지 않는다)."""
    import anthropic
    usage = dict(input_tokens=0, output_tokens=0)
    try:
        r = cl.messages.create(model=model, max_tokens=MAX_TOKENS, system=SYSTEM,
                               output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
                               messages=[{"role": "user", "content": f"<input>\n{text}\n</input>"}])
    except anthropic.APIStatusError as e:
        return dict(category="recommend", reply="", usage=usage, cost_usd=0.0, error=f"{e.status_code}: {e.message}")
    usage = dict(input_tokens=r.usage.input_tokens, output_tokens=r.usage.output_tokens)
    out = dict(category="recommend", reply="", usage=usage, cost_usd=round(gen.cost(usage, model), 6), error=None)
    if r.stop_reason in ("refusal", "max_tokens"):
        out["error"] = f"분류 실패 (stop_reason={r.stop_reason}), 추천 요청으로 보고 진행"
        return out
    try:
        d = json.loads("".join(b.text for b in r.content if b.type == "text"))
        out.update(category=d["category"], reply=d.get("reply", ""))
    except (json.JSONDecodeError, KeyError) as e:
        out["error"] = f"분류 결과 파싱 실패 ({e}), 추천 요청으로 보고 진행"
    return out
