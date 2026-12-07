"""화면으로 나가는 JSON 의 마지막 검사: 상품 ID (U + 숫자 5자리) 가 남아 있으면 "이 상품" 으로 바꾼다.

rag/verify.py 의 ID_RE 는 \\b 를 써서, ID 뒤에 조사가 붙으면 ("U00003는") 놓친다 (한글도 \\w 라서 경계가 없음).
그래서 데모 쪽에서는 영문 · 숫자에만 붙지 않았는지 보는 더 엄격한 패턴으로 한 번 더 지운다.
모든 API 응답 (데모 모드 · 챗봇 모드, 스트림 한 줄 한 줄 포함) 이 이 함수를 거친다 (server.py 의 send · ndjson_line).
RAG 파이프라인을 불러오지 않으므로 단위 시험에서 바로 쓸 수 있다.
"""
import re

ID_STRICT = re.compile(r"(?<![A-Za-z0-9])U\d{5}(?!\d)")
REPLACEMENT = "이 상품"


def scrub_text(s):
    return ID_STRICT.sub(REPLACEMENT, s)


def scrub(obj):
    """dict · list · str 을 따라 내려가며 모든 글 (dict 의 열쇠 포함) 에서 상품 ID 를 바꾼다. 원본은 고치지 않는다."""
    if isinstance(obj, str):
        return scrub_text(obj)
    if isinstance(obj, dict):
        return {scrub(k) if isinstance(k, str) else k: scrub(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [scrub(v) for v in obj]
    return obj


def has_id(text):
    return bool(ID_STRICT.search(text or ""))
