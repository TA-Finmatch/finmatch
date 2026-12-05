"""RAG 2단계: 검색된 상위 상품을 프롬프트에 넣을 글로 정리한다. 사용자 화면용 속성 요약도 여기서 만든다.

상품마다 <product id="U00003"> ... </product> 블록 하나. 속성은 corpus.jsonl 의 필드를 쓰고,
투자전략은 길이 차이가 커서 (중간값 약 570자, 최대 약 3,900자) 상품당 STRATEGY_MAX 자에서 자른다.
클래스만 다른 같은 조건 상품은 retrieve 에서 하나로 묶여 오고, 클래스 이름을 모두 적는다.
"""
import re

STRATEGY_MAX = 1200
RISK_LABEL = {1: "매우 높은 위험", 2: "높은 위험", 3: "다소 높은 위험", 4: "보통 위험", 5: "낮은 위험", 6: "매우 낮은 위험"}
# 데이터의 상품유형 '퇴직연금' 은 연금 계좌용 펀드 (퇴직연금 · 연금저축 등) 를 통틀어 부르는 분류다 (예: '연금저축계좌 전용' 펀드도 여기 속한다)
TYPE_LABEL = {"퇴직연금": "연금 상품 (퇴직연금·연금저축 등 연금 계좌용)"}


def account_label(p):
    """가입 구분 (일반 / 연금 / 미확인 / 가입 제한 (...)). search_text 에 이미 정리돼 있다."""
    m = re.search(r"가입 구분: ([^.]*)\.", p.get("search_text", ""))
    return m.group(1) if m else (p.get("account_type") or "미확인")


def yes_no(v):
    return {"유": "있음", "무": "없음"}.get(v, v)


def product_fields(p, classes=None):
    risk = p.get("risk_grade")
    strategy = (p.get("strategy") or "").strip() or "(투자전략 글 없음)"
    cut = len(strategy) > STRATEGY_MAX
    classes = classes if classes is not None else (p.get("class_list") or [])
    return [
        ("상품명", p["fund_name"]),
        ("클래스", " / ".join(classes) + (" (클래스 이름 외에 아래 정보는 모두 같음)" if len(classes) > 1 else "")),
        ("가입 구분", account_label(p)),
        ("상품유형", TYPE_LABEL.get(p.get("product_type"), p.get("product_type"))),
        ("투자유형", p.get("investment_type")),
        ("위험등급", f"{risk}등급 ({RISK_LABEL.get(risk, '미상')})" if risk is not None else "미상"),
        ("원금보장", p.get("protected_type")),
        ("만기", p.get("maturity_type")),
        ("세제혜택", yes_no(p.get("tax_type"))),
        ("납입 방식", p.get("payment_type")),
        ("중도해지", p.get("liquidity_conditions")),
        ("최대 손실률", p.get("loss_rate") or "미상"),
        ("투자전략", strategy[:STRATEGY_MAX] + (" …(이하 생략)" if cut else "")),
    ]


def format_product(item):
    p = item["product"]
    lines = [f'<product id="{item["unit_id"]}">']
    lines += [f"{k}: {v}" for k, v in product_fields(p, item.get("classes")) if v not in (None, "")]
    lines.append("</product>")
    return "\n".join(lines)


def build_context(top):
    """top: retrieve.Retriever.search 결과의 'top' (rank 순). 반환: 문맥 글."""
    return "\n\n".join(format_product(t) for t in top)


def spec_line(p):
    """사용자 화면용 속성 한 줄: 위험등급 · 세제혜택 · 만기 · 중도해지 · 가입 구분 · 납입 방식."""
    risk = p.get("risk_grade")
    parts = [f"{risk}등급 {RISK_LABEL.get(risk, '')}".strip() if risk is not None else None,
             f"세제혜택 {yes_no(p.get('tax_type'))}" if p.get("tax_type") else None,
             p.get("maturity_type"), p.get("liquidity_conditions")]
    acc = account_label(p)
    if acc not in ("미확인", "일반"):
        parts.append(f"{acc} 계좌" if acc == "연금" else acc)
    if p.get("payment_type") == "일시납":
        parts.append("일시납")
    return " · ".join(x for x in parts if x)
