"""화면 시험 (시스템 Google Chrome, headless). 서버는 conftest 의 fake_server (가짜 Claude) · nokey_server (키 없음 + 저장본).
실제 Claude API 는 부르지 않는다. 화면 글은 시험용 가짜 답이라 실제 답의 품질은 여기서 볼 수 없다 (test_real_smoke.py)."""
import json
import re

import pytest
from playwright.sync_api import expect

from conftest import ID_STRICT, needs_models

pytestmark = needs_models

Q1 = "30대 직장인인데 세액공제 되는 연금 펀드 추천해줘"
Q2 = "그중에 위험등급이 더 낮은 걸로만 다시 골라줘"
LONG = "가" * 501


def no_id_in_dom(page):
    assert not ID_STRICT.search(page.content()), "화면에 상품 ID 가 보임"


def answer_cards(page):
    return page.locator("#results > .cards:not(.more-cards) > .card")


# ── a) 데모 모드 ──────────────────────────────────────────────
def test_demo_example_chip(fake_server, page):
    page.goto(fake_server.url + "/")
    risk = page.locator("#risk-line")
    expect(risk).to_be_visible()                                   # 빈 화면
    expect(page.locator(".empty")).to_be_visible()
    expect(page.locator(".tabs a.on")).to_have_text("데모 모드")
    chips = page.locator("#chips .chip")
    expect(chips).to_have_count(4)
    chips.first.click()                                            # 누르면 바로 찾는다
    expect(risk).to_be_visible()                                   # 찾는 중
    expect(answer_cards(page)).to_have_count(3)                    # 후보 3개 (답변 대기)
    expect(page.locator(".headline .wait")).to_be_visible()        # 답변 기다리는 중 (가짜 Claude 0.8초)
    expect(risk).to_be_visible()
    expect(page.locator(".headline")).to_contain_text("시험용 가짜 답", timeout=20_000)
    expect(answer_cards(page)).to_have_count(2)                    # 답변이 고르지 않은 카드는 빠진다
    expect(page.locator(".dropped-note")).to_be_visible()
    expect(page.locator(".card .why li").first).to_be_visible()
    expect(page.locator(".card .caution").first).to_contain_text("유의할 점")
    expect(page.locator(".notices li").last).to_be_visible()       # RAG 위험 안내
    expect(risk).to_be_visible()                                   # 결과
    expect(page.locator("#more-btn, .more-btn")).to_have_count(1)  # 4~10위 더 보기
    no_id_in_dom(page)
    # 예시 질문은 분류 없이 바로 답변 (데모 모드 그대로)
    assert [r["kind"] for r in fake_server.fake_requests()][-1] == "generate"


def test_demo_typed_greeting_is_routed(fake_server, page):
    page.goto(fake_server.url + "/")
    page.fill("#q", "안녕하세요")
    page.click("#go")
    expect(page.locator(".guide")).to_contain_text("시험용 가짜 답", timeout=20_000)
    expect(page.locator("#risk-line")).to_be_visible()
    no_id_in_dom(page)


# ── b) 챗봇 모드: 대화 · 기억 · 복원 · 새 대화 · 인사 ─────────────
def test_chat_conversation(fake_server, page):
    page.goto(fake_server.url + "/chat")
    expect(page.locator(".tabs a.on")).to_have_text("챗봇 모드")
    expect(page.locator(".welcome .exq button")).to_have_count(4)
    expect(page.locator("#risk-line")).to_be_visible()
    q = page.locator("#q")

    # 1턴 (Enter 로 보내기)
    q.fill(Q1)
    q.press("Enter")
    expect(q).to_have_value("")                                    # 보낸 뒤 입력칸은 빈다
    expect(page.locator("#count")).to_have_text("")
    progress = page.locator(".msg.progress")
    expect(progress).to_contain_text("질문을 이해하고 있어요")
    expect(page.locator("#send")).to_be_disabled()                 # 도는 동안 보내기 막음
    q.fill("기다리는 동안 보낸 글")
    q.press("Enter")                                               # 무시돼야 한다
    expect(progress).to_contain_text("추천 이유를 정리하고 있어요", timeout=20_000)
    expect(page.locator(".msg.answer").first.locator(".ccard")).to_have_count(2, timeout=20_000)
    expect(page.locator(".msg.user")).to_have_count(1)
    assert page.evaluate("window.__trails").pop() == "route retrieve generate"
    first = page.locator(".msg.answer").first
    expect(first.locator(".ans-head")).to_contain_text("시험용 가짜 답")
    expect(first.locator(".ccard .reason1").first).to_be_visible()
    expect(first.locator(".ccard .meter").first).to_be_visible()
    first.locator(".ccard .more-toggle").first.click()             # 자세히: 이유 · 발췌 · 유의할 점
    expect(first.locator(".ccard .detail").first).to_contain_text("상품 설명 발췌")
    expect(first.locator(".ccard .detail").first).to_contain_text("유의할 점")
    expect(first.locator(".ans-notes li").last).to_be_visible()    # RAG 위험 안내
    q.fill("")

    # 2턴: 앞 대화가 분류 · 답변 요청에 들어가야 한다
    n_before = len(fake_server.fake_requests())
    q.fill(Q2)
    page.click("#send")
    expect(page.locator(".msg.answer")).to_have_count(2, timeout=20_000)
    new = fake_server.fake_requests()[n_before:]
    route = [r for r in new if r["kind"] == "route"][-1]["content"]
    assert "<history>" in route and f"고객: {Q1}" in route and Q2 in route
    gen_q = re.search(r"<question>\n(.*?)\n</question>", [r for r in new if r["kind"] == "generate"][-1]["content"], re.S).group(1)
    assert gen_q == f"{Q1} {Q2}"                                   # 분류가 다시 쓴 한 문장으로 검색 · 답변했다

    # 서버 대화 파일
    cid = page.evaluate("localStorage.getItem('finmatch.chat.conversation')")
    conv = fake_server.conversations()[cid]
    assert [t["user"] for t in conv["turns"]] == [Q1, Q2]
    assert [m["role"] for m in conv["history"]] == ["user", "assistant", "user", "assistant"]
    assert not ID_STRICT.search(json.dumps(conv, ensure_ascii=False))

    # 다시 열면 서버에서 복원
    page.reload()
    expect(page.locator(".msg.user")).to_have_count(2)
    expect(page.locator(".msg.answer")).to_have_count(2)
    expect(page.locator(".welcome")).to_have_count(0)
    no_id_in_dom(page)

    # 새 대화
    page.click("#new-chat")
    expect(page.locator(".welcome .exq button")).to_have_count(4)
    expect(page.locator(".msg")).to_have_count(0)
    assert page.evaluate("localStorage.getItem('finmatch.chat.conversation')") is None
    page.reload()
    expect(page.locator(".welcome .exq button")).to_have_count(4)

    # 인사는 글 말풍선 (상품 카드 없음)
    q.fill("안녕하세요")
    q.press("Enter")
    routed = page.locator(".msg.bot.routed")
    expect(routed).to_contain_text("시험용 가짜 답", timeout=20_000)
    expect(page.locator(".ccard")).to_have_count(0)
    assert page.evaluate("window.__trails").pop() == "route"
    no_id_in_dom(page)


# ── c) 챗봇 모드 예시 단추 ─────────────────────────────────────
def test_chat_example_button_fake(fake_server, page):
    page.goto(fake_server.url + "/chat")
    n_route = sum(r["kind"] == "route" for r in fake_server.fake_requests())
    page.locator(".welcome .exq button").first.click()
    expect(page.locator(".msg.answer .ccard")).to_have_count(2, timeout=20_000)
    expect(page.locator("#q")).to_have_value("")                   # 입력칸은 그대로 비어 있다
    expect(page.locator(".msg.user")).to_have_count(1)
    assert sum(r["kind"] == "route" for r in fake_server.fake_requests()) == n_route   # 예시는 분류하지 않음
    assert page.evaluate("window.__trails").pop() == "retrieve generate"
    # 예시 다음 이어 묻기: 분류 요청에 예시 턴이 history 로 들어간다
    n_before = len(fake_server.fake_requests())
    page.fill("#q", Q2)
    page.press("#q", "Enter")
    expect(page.locator(".msg.answer")).to_have_count(2, timeout=20_000)
    route = [r for r in fake_server.fake_requests()[n_before:] if r["kind"] == "route"][-1]["content"]
    assert "<history>" in route and "\n고객: " in route and "\n서비스: " in route
    no_id_in_dom(page)


def test_demo_presenter_mode(fake_server, page):
    page.goto(fake_server.url + "/")
    page.click(".ptoggle")                                         # 발표자 모드 켜기
    expect(page.locator("#picker")).to_be_visible()
    items = page.locator("#picker-list li[data-qid]")
    expect(items.first).to_be_visible()
    items.nth(5).click()                                           # test 질문 하나 고르기 (질문 칸이 채워짐)
    expect(page.locator("#q")).not_to_have_value("")
    page.click("#go")
    expect(page.locator(".ppanel")).to_contain_text("정답 상품")    # 정답 순위 요약 (발표자만)
    expect(page.locator(".card .pmeta").first).to_be_visible()     # 점수 · 1단계 순위
    expect(page.locator(".headline")).to_contain_text("시험용 가짜 답", timeout=20_000)
    page.click(".more-btn")
    expect(page.locator(".more-cards .card")).to_have_count(7)
    page.reload()
    expect(page.locator("#presenter")).to_be_checked()             # 브라우저에 기억
    no_id_in_dom(page)


def test_chat_reload_during_first_turn(fake_server, page):
    page.goto(fake_server.url + "/chat")
    page.fill("#q", Q1)
    page.press("#q", "Enter")
    expect(page.locator(".msg.progress")).to_be_visible()
    page.wait_for_function("localStorage.getItem('finmatch.chat.conversation') !== null")
    page.reload()                                                  # 첫 턴이 도는 중에 새로 고침
    expect(page.locator(".msg.progress")).to_contain_text("답을 만들고 있어요")
    expect(page.locator(".msg.answer .ccard")).to_have_count(2, timeout=20_000)
    expect(page.locator(".msg.user")).to_have_count(1)


def test_chat_example_from_cache_without_key(nokey_server, page):
    page.goto(nokey_server.url + "/chat")
    page.locator(".welcome .exq button").nth(1).click()
    expect(page.locator(".msg.answer .ccard").first).to_be_visible(timeout=20_000)
    expect(page.locator(".msg.answer .ans-head")).to_contain_text("시험용 가짜 답")   # 저장본 (가짜 Claude 로 만든 것)
    expect(page.locator("#q")).to_have_value("")
    assert nokey_server.fake_requests() == []                     # 키 없는 서버는 아무것도 부르지 않음
    # 이어서 손으로 쓴 질문은 실시간이라 키가 없다는 안내
    page.fill("#q", Q2)
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot.err")).to_contain_text("API 키 없음", timeout=20_000)
    no_id_in_dom(page)


def test_demo_without_key(nokey_server, page):
    page.goto(nokey_server.url + "/")
    page.locator("#chips .chip").first.click()                     # 예시는 저장본
    expect(page.locator(".headline")).to_contain_text("시험용 가짜 답", timeout=20_000)
    page.fill("#q", Q1)
    page.click("#go")                                               # 손으로 쓴 질문은 카드만 + 안내
    expect(page.locator(".headline .msg")).to_contain_text("답변 서비스가 아직 연결되지 않았어요", timeout=20_000)
    expect(answer_cards(page)).to_have_count(3)
    expect(page.locator("#risk-line")).to_be_visible()


# ── d) 500자 한도 ─────────────────────────────────────────────
def test_long_input_blocked_chat(fake_server, page):
    page.goto(fake_server.url + "/chat")
    expect(page.locator(".welcome")).to_be_visible()
    page.fill("#q", LONG)
    expect(page.locator("#count")).to_have_class(re.compile(r"\bover\b"))
    page.press("#q", "Enter")
    expect(page.locator("#composer-err")).to_contain_text("500자까지")
    expect(page.locator(".msg")).to_have_count(0)                  # 보내지 않음
    expect(page.locator("#q")).to_have_value(LONG)                 # 글은 그대로 둔다


def test_long_input_blocked_demo(fake_server, page):
    page.goto(fake_server.url + "/")
    page.fill("#q", LONG)
    page.click("#go")
    expect(page.locator(".error-box")).to_contain_text("500자까지")
    expect(page.locator("#risk-line")).to_be_visible()             # 오류 화면에서도 위험 안내


def test_long_input_rejected_by_server(fake_server):
    code, body = fake_server.post("/api/chat", {"message": LONG})
    assert code == 413 and "500자" in json.loads(body)["detail"]
    code, body = fake_server.post("/api/search", {"question": LONG})
    assert code == 413
    code, _ = fake_server.post("/api/chat", {"message": "   "})
    assert code == 400


# ── 대화 ID 검사 · 동시 턴 ──────────────────────────────────────
def test_chat_id_validation(fake_server):
    code, _ = fake_server.post("/api/chat", {"conversation_id": "../../etc/passwd", "message": "안녕하세요"})
    assert code == 400
    with pytest.raises(Exception) as e:
        fake_server.get_json("/api/chat/" + "Z" * 32)
    assert getattr(e.value, "code", None) == 400
    with pytest.raises(Exception) as e:
        fake_server.get_json("/api/chat/" + "0" * 32)
    assert getattr(e.value, "code", None) == 404


def test_chat_same_conversation_one_turn_at_a_time(fake_server):
    import threading
    code, body = fake_server.post("/api/chat", {"message": "안녕하세요"})
    cid = json.loads(body.decode().splitlines()[0])["conversation_id"]
    results = []
    t = threading.Thread(target=lambda: results.append(fake_server.post("/api/chat", {"conversation_id": cid, "message": Q1})))
    t.start()
    import time
    time.sleep(0.3)                                                # 첫 요청이 도는 중 (가짜 Claude 0.8초 × 2)
    code2, body2 = fake_server.post("/api/chat", {"conversation_id": cid, "message": Q2})
    t.join()
    assert code2 == 409 and "기다려" in json.loads(body2)["detail"]
    assert results[0][0] == 200 and b'"type": "done"' in results[0][1]
