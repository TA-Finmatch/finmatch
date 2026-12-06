"""verify.py 의 고객 문장 속 상품 ID 정리 시험. 예문과 상품명은 모두 지어낸 것이다.

돌리기: python rag/test_verify_ids.py  (pytest 가 있으면 pytest rag/test_verify_ids.py 도 된다)
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                            # 같은 이름의 다른 verify.py 가 먼저 잡히지 않게
import verify  # noqa: E402

assert os.path.dirname(os.path.abspath(verify.__file__)) == HERE, verify.__file__

BARE = re.compile(r"(?<![A-Za-z0-9])U\d{5}(?!\d)")

CASES = [
    ("첫 번째 상품(U00003)은 채권형이라 변동이 적어서 추천했어요.", "첫 번째 상품은 채권형이라 변동이 적어서 추천했어요."),
    ("U00003 상품은 매달 나눠 넣을 수 있어서 추천했어요.", "이 상품은 매달 나눠 넣을 수 있어서 추천했어요."),
    ("U00003은 위험등급이 낮아서 추천했어요.", "이 상품은 위험등급이 낮아서 추천했어요."),
    ("U00003보다 U00017이 수수료가 낮아요.", "이 상품보다 이 상품이 수수료가 낮아요."),  # 알려진 어색한 경우
    ("이 상품U00003 은 연금저축 계좌로 가입할 수 있어요.", "이 상품은 연금저축 계좌로 가입할 수 있어요."),
    ("수익률 U123456 같은 긴 번호는 ID 가 아니에요.", "수익률 U123456 같은 긴 번호는 ID 가 아니에요."),
    ("[U00003] 채권 비중이 높아요.", "채권 비중이 높아요."),
    ("채권 비중이 높아요 [U00003]", "채권 비중이 높아요"),
    ("[U00003]은 위험등급이 낮아요.", "이 상품은 위험등급이 낮아요."),
    ("상품U00003 은행 계좌로 자동이체할 수 있어요.", "상품 은행 계좌로 자동이체할 수 있어요."),  # '은행' 의 '은' 은 조사가 아니다
    ("U00003 이 상품은 환매가 자유로워요.", "이 상품은 환매가 자유로워요."),  # '이 상품' 앞의 ID 는 지우기만 한다
    ("U00003이 상품 중에서 수수료가 가장 낮아요.", "이 상품이 상품 중에서 수수료가 가장 낮아요."),  # 붙은 '이' 는 조사
    ("U00002는 환매가 자유로워요.", "이 상품은 환매가 자유로워요."),  # 조사를 '상품' 받침에 맞춘다
    ("U00004가 수수료가 낮아요.", "이 상품이 수수료가 낮아요."),
    ("U00005를 추천했어요.", "이 상품을 추천했어요."),
    ("U00009와 비교하면 변동이 적어요.", "이 상품과 비교하면 변동이 적어요."),
    ("U00001로 매달 넣을 수 있어요.", "이 상품으로 매달 넣을 수 있어요."),
    ("상품U00002 는 채권형이에요.", "상품은 채권형이에요."),
    ("ID 가 없는 문장은 그대로예요.", "ID 가 없는 문장은 그대로예요."),
]


def test_strip_ids_text():
    for src, want in CASES:
        got = verify.strip_ids_text(src).strip()
        assert got == want, (src, got, want)
        assert not BARE.search(got), got


def test_empty():
    assert verify.strip_ids_text(None) is None
    assert verify.strip_ids_text("") == ""


def test_strip_ids_report():
    for src, want in CASES:
        rep = dict(ids_in_text=[])
        got = verify._strip_ids(src, rep, "headline")
        assert got == want, (src, got, want)
        assert rep["ids_in_text"] == (["headline"] if BARE.search(src) else []), (src, rep)
    for empty in (None, ""):
        rep = dict(ids_in_text=[])
        assert verify._strip_ids(empty, rep, "headline") == empty
        assert rep["ids_in_text"] == []


def test_id_re_still_detects():
    assert verify.ID_RE.search("U00003은")
    assert verify.ID_RE.search("상품U00003 은")
    assert not verify.ID_RE.search("U123456")


# 상품명이 있을 때 (verify 가 검색된 상품으로 넘겨 주는 경우). 끝소리가 서로 다른 지어낸 이름들
NAMES = {
    "U00003": "가나다 글로벌 주식 펀드(주식)",   # 닫는 괄호 앞 '식' (받침 있음)
    "U00017": "라마바 단기채 펀드 A",            # 영문 A = 에이 (받침 없음)
    "U00021": "사아자 인컴 펀드 L",              # 영문 L = 엘 (ㄹ 받침 → '로')
    "U00022": "사아자 인컴 펀드 M",              # 영문 M = 엠 (받침 있음)
    "U00030": "차카타 배당 펀드 2",              # 2 = 이 (받침 없음)
    "U00031": "파하 혼합 펀드 3",                # 3 = 삼 (받침 있음)
    "U00032": "가가 성장 펀드 7",                # 7 = 칠 (ㄹ 받침 → '로')
    "U00033": "나나 펀드 10",                    # 10 = 십 (받침 있음)
}
OWN = {"U00003"}

NAMED_CASES = [  # (문장, self_ids, 기대)
    # 자기 ID 는 '이 상품', 다른 상품 ID 는 그 이름
    ("U00003보다 U00017이 수수료가 낮아요.", OWN, "이 상품보다 라마바 단기채 펀드 A가 수수료가 낮아요."),
    # headline 처럼 자기 ID 가 없으면 둘 다 이름
    ("U00003보다 U00017이 수수료가 낮아요.", (), "가나다 글로벌 주식 펀드(주식)보다 라마바 단기채 펀드 A가 수수료가 낮아요."),
    # 검색되지 않은 ID 는 어디서나 '이 상품'
    ("U00099는 처음 보는 번호예요.", OWN, "이 상품은 처음 보는 번호예요."),
    ("U00099는 처음 보는 번호예요.", (), "이 상품은 처음 보는 번호예요."),
    # 닫는 괄호는 건너뛰고 그 앞 글자 '식' 으로 조사를 고른다
    ("U00003는 변동이 커요.", (), "가나다 글로벌 주식 펀드(주식)은 변동이 커요."),
    ("U00003로 옮길 수 있어요.", (), "가나다 글로벌 주식 펀드(주식)으로 옮길 수 있어요."),
    ("U00003가 변동이 커요.", (), "가나다 글로벌 주식 펀드(주식)이 변동이 커요."),
    # 영문 글자로 끝나는 이름
    ("U00017은 변동이 적어요.", OWN, "라마바 단기채 펀드 A는 변동이 적어요."),
    ("U00017을 함께 보세요.", OWN, "라마바 단기채 펀드 A를 함께 보세요."),
    ("U00017과 비교하면 변동이 적어요.", OWN, "라마바 단기채 펀드 A와 비교하면 변동이 적어요."),
    ("U00021으로 옮길 수 있어요.", OWN, "사아자 인컴 펀드 L로 옮길 수 있어요."),
    ("U00021와 비교하면 변동이 적어요.", OWN, "사아자 인컴 펀드 L과 비교하면 변동이 적어요."),
    ("U00022는 변동이 적어요.", OWN, "사아자 인컴 펀드 M은 변동이 적어요."),
    # 숫자로 끝나는 이름 (한국어로 읽는다)
    ("U00030은 배당을 줘요.", OWN, "차카타 배당 펀드 2는 배당을 줘요."),
    ("U00031는 섞어 담아요.", OWN, "파하 혼합 펀드 3은 섞어 담아요."),
    ("U00032으로 옮길 수 있어요.", OWN, "가가 성장 펀드 7로 옮길 수 있어요."),
    ("U00033가 가장 오래됐어요.", OWN, "나나 펀드 10이 가장 오래됐어요."),
    # 괄호 규칙: 덧붙인 괄호는 지우고, 문장 맨 앞 괄호는 바꾼다
    ("라마바 펀드(U00017)는 변동이 적어요.", OWN, "라마바 펀드는 변동이 적어요."),
    ("[U00017]은 변동이 적어요.", OWN, "라마바 단기채 펀드 A는 변동이 적어요."),
    ("[U00003]는 변동이 커요.", OWN, "이 상품은 변동이 커요."),  # 이름을 줄 때는 '이 상품' 뒤 조사도 맞춘다
    # '상품' 과 붙은 ID: 다른 상품이면 '상품' 을 이름으로 갈음한다 ('<이름> 상품' 으로 쓰지 않는다)
    ("U00017 상품은 변동이 적어요.", OWN, "라마바 단기채 펀드 A는 변동이 적어요."),
    ("U00017 이 상품은 변동이 적어요.", OWN, "라마바 단기채 펀드 A는 변동이 적어요."),
    ("다른 상품U00017은 변동이 적어요.", OWN, "다른 라마바 단기채 펀드 A는 변동이 적어요."),
    ("U00017 상품군에 속해요.", OWN, "라마바 단기채 펀드 A 상품군에 속해요."),  # '상품군' 은 지우지 않는다
    ("U00003 상품은 매달 넣을 수 있어요.", OWN, "이 상품은 매달 넣을 수 있어요."),
    ("상품U00003 은 매달 넣을 수 있어요.", OWN, "상품은 매달 넣을 수 있어요."),
    ("이 상품U00017 은 변동이 적어요.", OWN, "라마바 단기채 펀드 A는 변동이 적어요."),  # 이름 앞의 '이 ' 도 같이 지운다
    ("이 상품U00003 은 변동이 커요.", OWN, "이 상품은 변동이 커요."),
    ("같이 상품U00017을 보세요.", OWN, "같이 라마바 단기채 펀드 A를 보세요."),  # '같이' 의 '이' 는 지우지 않는다
    # 받침과 상관없는 조사는 그대로
    ("U00017의 수수료가 낮아요.", OWN, "라마바 단기채 펀드 A의 수수료가 낮아요."),
    # 조사 뒤에 조사가 더 붙은 것은 앞 조사만 맞춘다
    ("U00017과는 달리 변동이 적어요.", OWN, "라마바 단기채 펀드 A와는 달리 변동이 적어요."),
    ("U00003로는 부족해요.", (), "가나다 글로벌 주식 펀드(주식)으로는 부족해요."),
    ("U00021으로도 옮길 수 있어요.", OWN, "사아자 인컴 펀드 L로도 옮길 수 있어요."),
    ("U00017 상품과는 달라요.", OWN, "라마바 단기채 펀드 A와는 달라요."),
    ("[U00017]과는 달라요.", OWN, "라마바 단기채 펀드 A와는 달라요."),
    ("U00017이나 U00003 중에서 골라요.", (), "라마바 단기채 펀드 A나 가나다 글로벌 주식 펀드(주식) 중에서 골라요."),
    ("U00017이랑 비교해 보세요.", OWN, "라마바 단기채 펀드 A랑 비교해 보세요."),
    ("가장 맞는 상품은 U00017이에요.", (), "가장 맞는 상품은 라마바 단기채 펀드 A예요."),
    ("가장 맞는 상품은 U00003예요.", (), "가장 맞는 상품은 가나다 글로벌 주식 펀드(주식)이에요."),
]


def test_no_names_keeps_old_compound_form():
    # 인자 없는 호출은 첫 커밋 결과를 그대로 둔다 (겹조사는 맞추지 않는다)
    assert verify.strip_ids_text("U00017와는 달라요.") == "이 상품와는 달라요."
    assert verify.strip_ids_text("[U00003]는 낮아요.") == "이 상품는 낮아요."


def test_strip_ids_text_named():
    for src, own, want in NAMED_CASES:
        got = verify.strip_ids_text(src, names=NAMES, self_ids=own).strip()
        assert got == want, (src, got, want)
        assert not BARE.search(got), got


def test_named_empty_map_is_like_no_names():
    # 이름 지도를 줘도 아는 ID 가 없으면 인자 없이 부른 것과 같다 (위 예문에는 '[U00003]는' 처럼 조사가 어긋나는 문장이 없다)
    for src, want in CASES:
        got = verify.strip_ids_text(src, names={}).strip()
        assert got == want, (src, got, want)


def test_josa_rule():
    assert verify._josa("가나다 펀드(주식)", "는") == "은"
    assert verify._josa("가나다 펀드 [채권] ", "가") == "이"   # 닫는 괄호 · 공백 건너뜀
    assert verify._josa("가나다 펀드", "은") == "는"
    assert verify._josa("가나다 펀드 C-e", "을") == "를"       # e = 이
    assert verify._josa("가나다 펀드 R", "으로") == "로"       # R = 알
    assert verify._josa("가나다 펀드 N", "와") == "과"         # N = 엔
    assert verify._josa("가나다 펀드 8", "으로") == "로"       # 8 = 팔
    assert verify._josa("가나다 펀드 6", "로") == "으로"       # 6 = 육
    assert verify._josa("가나다 펀드 9", "이") == "가"         # 9 = 구
    assert verify._josa("가나다 펀드+", "은") == "는"          # 기호는 받침 없는 꼴
    assert verify._josa("가나다 펀드 A", "이에요") == "예요"
    assert verify._josa("가나다 펀드", "에서") == "에서"
    assert verify._josa("가나다 펀드", "") == ""


def _top():
    def prod(name, strategy):
        return dict(fund_name=name, strategy=strategy, risk_grade=4, tax_type="무", maturity_type="만기 없음")
    return [
        dict(rank=1, unit_id="U00003", members=["U00003"], classes=["A"], product=prod(NAMES["U00003"], "국내외 주식에 나눠 투자합니다.")),
        dict(rank=2, unit_id="U00017", members=["U00017", "U00018"], classes=["A", "C"],
             product=prod(NAMES["U00017"], "만기가 짧은 채권에 투자합니다.")),
    ]


def test_verify_end_to_end():
    answer = dict(
        has_suitable=True,
        headline="U00003과 U00018을 골랐어요.",                     # U00018 은 U00017 묶음의 클래스 ID
        recommendations=[
            dict(product_id="U00003", excerpt="", caution="U00003는 원금 손실이 날 수 있어요.",
                 reasons=["U00003보다 U00017이 변동이 적지만 U00003은 기대수익이 높아요.", "U00018과 함께 보면 좋아요.",
                          "U00099는 비교 대상이 아니에요."]),
            dict(product_id="U00018", excerpt="",                       # 모델이 클래스 ID 로 답한 경우
                 reasons=["U00018은 만기가 짧은 채권에 투자해요.", "U00017 상품은 U00003보다 변동이 적어요."]),
        ],
        not_recommended=[],
        common_cautions=["U00017는 금리가 오르면 값이 내릴 수 있어요."],
    )
    a, rep = verify.verify(answer, _top())
    r1, r2 = a["recommendations"]
    assert a["headline"] == "가나다 글로벌 주식 펀드(주식)과 라마바 단기채 펀드 A를 골랐어요.", a["headline"]
    assert r1["reasons"] == ["이 상품보다 라마바 단기채 펀드 A가 변동이 적지만 이 상품은 기대수익이 높아요.",
                             "라마바 단기채 펀드 A와 함께 보면 좋아요.",
                             "이 상품은 비교 대상이 아니에요."], r1["reasons"]
    assert r1["caution"] == "이 상품은 원금 손실이 날 수 있어요.", r1["caution"]
    assert r2["product_id"] == "U00017"
    assert r2["reasons"] == ["이 상품은 만기가 짧은 채권에 투자해요.",
                             "이 상품은 가나다 글로벌 주식 펀드(주식)보다 변동이 적어요."], r2["reasons"]
    assert a["common_cautions"] == ["라마바 단기채 펀드 A는 금리가 오르면 값이 내릴 수 있어요."], a["common_cautions"]
    assert rep["ids_in_text"] == (["U00003 reasons"] * 3 + ["U00003 caution"] + ["U00017 reasons"] * 2
                                  + ["headline", "common_cautions"]), rep["ids_in_text"]
    assert rep["unknown_ids"] == [] and rep["ok"]
    for line in verify.render(a).splitlines():
        assert not BARE.search(line), line


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
