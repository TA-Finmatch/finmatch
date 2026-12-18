"""RAG 0단계: 입력 분류. 검색 전에 추천 요청인지 먼저 판단한다 (Claude Haiku 5.5).

  recommend : 투자 상품 추천 요청이고, 고객 조건이 하나 이상 있다 → 검색·답변으로 진행
  need_info : 추천을 원하지만 조건이 없어 고를 수 없다 (예: "펀드 추천해줘") → 필요한 조건을 묻는 안내
  unrelated : 인사, 잡담, 개별 종목·시세처럼 다루지 않는 요청 → 이 서비스가 하는 일을 짧게 안내

대화를 이어 가려면 이전 대화 (history) 를 같이 넘긴다. 그러면 분류와 함께 검색용 질문 한 문장 (query) 을 받는다.
  예: "펀드 추천해줘" → (조건 부족 안내) → "안정형이고 연금 계좌로요" → query "안정형이고 연금 계좌로 가입할 수 있는 펀드를 추천해줘"
  검색 모델은 한 문장 질문으로 학습돼서, 대화 전체 대신 이 한 문장으로 검색한다. 이전 대화가 없으면 query 를 쓰지 않는다 (입력 그대로 검색).
분류 호출이 실패하면 막지 않고 recommend 로 보고 진행한다 (query 는 비워서 입력 그대로 검색).
데이터셋 질문 (question_id) 은 모두 추천 질문이라 분류하지 않는다 (pipeline 이 건너뛴다).
"""
import json

import generate as gen

MODEL = "claude-haiku-5-5"
EFFORT = "low"
MAX_TOKENS = 1500
ROUTE_VERSION = "v3"
MAX_TURNS = 5                                   # 이전 대화는 최근 5턴 (질문 + 답) 만 넘긴다

# 안내 문구는 데이터에 맞춘다. 상품 3,871개 = 여러 운용사의 펀드 + NH투자증권 파생결합증권 237개.
# 상품마다 실제로 갈리는 속성: 위험등급 (1~6), 상품유형, 세제혜택, 가입 계좌 (일반 / 연금), 만기 (대부분 없음, 3년은 파생결합증권).
# 원금 보장 (전부 비보장) 과 중도해지 (전부 가능) 는 모든 상품이 같아서 묻지 않는다.
SYSTEM = """당신은 금융 상품 추천 서비스의 입력 분류기입니다. 이 서비스는 여러 운용사의 펀드와 증권사의 파생결합증권 중에서 고객 조건에 맞는 상품을 찾아 줍니다. 개별 주식 종목, 시세, 뉴스, 예금·보험은 다루지 않습니다.
사용자 입력 하나를 보고 아래 셋 중 하나로 분류합니다.

- recommend: 펀드·파생결합증권 등 투자 상품 추천을 원하고, 고를 수 있는 조건이 하나 이상 있다.
  조건 예: 나이, 소득·자산, 투자 목적 (노후, 교육비 등), 투자 기간, 감당할 수 있는 손실·위험 정도, 원하는 상품 유형 (주식형, 채권형, 재간접, 파생형, 단기금융, 연금), 투자 지역·자산 (미국 주식 등), 세제혜택, 연금 계좌, 만기, 납입 방식 (일시납 / 추가납입).
- need_info: 추천을 원하지만 조건이 하나도 없어 고를 수 없다. 예: "펀드 추천해줘", "뭐 사면 돼요?"
- unrelated: 인사, 잡담, 투자 상품 추천과 관계없는 말, 또는 개별 주식 종목·시세·뉴스·예금·보험처럼 이 서비스가 다루지 않는 요청.

reply 는 recommend 가 아닐 때 고객에게 보여줄 짧은 답 ('~해요' 체) 입니다.
- need_info: 아래 조건을 고객이 답하기 쉬운 말로 묻습니다. 목록으로 써도 됩니다.
  1) 손실을 어느 정도까지 감당할 수 있는지 (원금 손실을 거의 원하지 않음 ~ 큰 변동도 괜찮음)
  2) 원하는 상품 유형 (주식형, 채권형, 여러 자산에 나눠 투자하는 재간접, 파생결합증권 같은 파생형, 단기금융, 연금)
  3) 세제혜택이나 연금 계좌 (연금저축·퇴직연금) 가 필요한지
  4) 만기가 있어도 되는지 (만기 없이 언제든 환매 / 3년 만기 상품)
  투자 목적과 기간도 짧게 함께 물어봅니다. 원금 보장이나 중도해지 가능 여부는 묻지 않습니다.
- unrelated: 인사에는 인사로 답하고, 이 서비스가 여러 운용사의 펀드와 파생결합증권 중에서 조건에 맞는 상품을 찾아 준다고 두세 문장으로 안내합니다. 개별 종목·시세처럼 다루지 않는 요청이면 그 점을 먼저 짧게 밝힙니다.
recommend 이면 reply 는 빈 문자열입니다. 애매하면 recommend 로 분류합니다 (조건이 조금이라도 있으면 recommend).

<history> 가 있으면 같은 고객과 나눈 이전 대화입니다 (오래된 것부터).
- 이번 입력만으로는 조건이 없어도, 이전 대화에서 고객이 말한 조건과 합쳐 고를 수 있으면 recommend 입니다. 예: 이전에 "펀드 추천해줘", 이번에 "안정형이요" → recommend.
- need_info 의 reply 는 이전 대화에서 이미 들은 조건은 다시 묻지 않고, 아직 모르는 것만 묻습니다.
- query: recommend 일 때, 이전 대화와 이번 입력에서 고객이 말한 조건을 모두 담은 추천 요청 한 문장을 고객의 말투로 씁니다. 고객이 말한 조건을 빠뜨리지 말고, 말하지 않은 조건은 지어내지 않습니다. 이번 입력이 이전 조건을 바꾸면 (예: "좀 더 공격적으로", "연금 말고 일반 계좌로") 바뀐 조건을 씁니다. 이미 추천한 상품에 대해 묻는 말이면 이전 조건을 그대로 담아 씁니다.
- <history> 가 없으면 query 는 이번 입력을 그대로 씁니다. recommend 가 아니면 query 는 빈 문자열입니다."""

SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["category", "reply", "query"],
    "properties": {
        "category": {"type": "string", "enum": ["recommend", "need_info", "unrelated"]},
        "reply": {"type": "string"},
        "query": {"type": "string"},
    },
}


def format_history(history, max_turns=MAX_TURNS):
    """history: [{"role": "user" | "assistant", "text": ...}, ...] (오래된 것부터). 최근 max_turns 턴만 글로 만든다."""
    h = [m for m in (history or []) if m.get("text")][-2 * max_turns:]
    who = {"user": "고객", "assistant": "서비스"}
    return "\n".join(f"{who.get(m['role'], m['role'])}: {m['text']}" for m in h)


def classify(cl, text, model=MODEL, history=None):
    """반환: dict(category, reply, query, usage, cost_usd, error). 실패하면 category='recommend', query='' (막지 않는다).
    query 는 history 가 있을 때만 검색에 쓴다 (pipeline)."""
    import anthropic
    usage = dict(input_tokens=0, output_tokens=0)
    hist = format_history(history)
    content = (f"<history>\n{hist}\n</history>\n\n" if hist else "") + f"<input>\n{text}\n</input>"
    try:
        r = cl.messages.create(model=model, max_tokens=MAX_TOKENS, system=SYSTEM,
                               output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
                               messages=[{"role": "user", "content": content}])
    except anthropic.APIStatusError as e:
        return dict(category="recommend", reply="", query="", usage=usage, cost_usd=0.0, error=f"{e.status_code}: {e.message}")
    usage = dict(input_tokens=r.usage.input_tokens, output_tokens=r.usage.output_tokens)
    out = dict(category="recommend", reply="", query="", usage=usage, cost_usd=round(gen.cost(usage, model), 6), error=None)
    if r.stop_reason in ("refusal", "max_tokens"):
        out["error"] = f"분류 실패 (stop_reason={r.stop_reason}), 추천 요청으로 보고 진행"
        return out
    try:
        d = json.loads("".join(b.text for b in r.content if b.type == "text"))
        out.update(category=d["category"], reply=d.get("reply", ""), query=(d.get("query") or "").strip())
    except (json.JSONDecodeError, KeyError) as e:
        out["error"] = f"분류 결과 파싱 실패 ({e}), 추천 요청으로 보고 진행"
    return out
