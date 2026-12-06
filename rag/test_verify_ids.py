"""verify.py 의 고객 문장 속 상품 ID 정리 시험. 예문은 지어낸 문장이다.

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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
