"""화면 시험 (시스템 Google Chrome, headless). 서버는 conftest 의 fake_server (가짜 Claude) · fake_cached_server (가짜 Claude + 저장본)
· nokey_server (키 없음 + 저장본) · nokey_empty_server (키도 저장본도 없음).
실제 Claude API 는 부르지 않는다. 화면 글은 시험용 가짜 답이라 실제 답의 품질은 여기서 볼 수 없다 (test_real_smoke.py)."""
import json
import re

import pytest
from playwright.sync_api import expect

from conftest import CACHE_MARK, ID_STRICT, needs_models

pytestmark = needs_models

Q1 = "30대 직장인인데 세액공제 되는 연금 펀드 추천해줘"
Q2 = "그중에 위험등급이 더 낮은 걸로만 다시 골라줘"
LONG = "가" * 501


def no_id_in_dom(page):
    assert not ID_STRICT.search(page.content()), "화면에 상품 ID 가 보임"


def answer_cards(page):
    return page.locator("#results > .cards:not(.more-cards) > .card")


CID_KEY = "finmatch.chat.conversation"
HANDOFF_KEY = "finmatch.handoff"


def presenter_on(page):
    """데모 모드에서 발표자 모드를 켠다 (그 자리에서 카드를 찾는 옛 흐름. 단추 이름은 "찾기")."""
    expect(page.locator("#go")).to_have_text("대화 시작")
    page.click(".ptoggle")
    expect(page.locator("#go")).to_have_text("찾기")


def chat_cid(page):
    return page.evaluate(f"localStorage.getItem('{CID_KEY}')")


def handoff_left(page):
    return page.evaluate(f"sessionStorage.getItem('{HANDOFF_KEY}')")


# ── a) 데모 모드 ──────────────────────────────────────────────
def test_demo_example_chip(fake_server, page):
    page.goto(fake_server.url + "/")
    risk = page.locator("#risk-line")
    expect(risk).to_be_visible()                                   # 빈 화면
    expect(page.locator(".empty")).to_be_visible()
    expect(page.locator(".tabs a.on")).to_have_text("데모 모드")
    presenter_on(page)                                             # 그 자리에서 찾는 흐름은 발표자 모드에서만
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
    presenter_on(page)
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
    expect(page.locator("#exbar")).to_be_hidden()                  # 첫 화면에는 큰 예시 단추만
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
    expect(page.locator("#exbar")).to_be_visible()                 # 대화가 시작되면 예시 줄이 보인다
    expect(page.locator("#exbar .chip").first).to_be_disabled()    # 도는 동안 예시도 누를 수 없음
    q.fill("기다리는 동안 보낸 글")
    q.press("Enter")                                               # 무시돼야 한다
    expect(progress).to_contain_text("추천 이유를 정리하고 있어요", timeout=20_000)
    expect(page.locator(".msg.answer").first.locator(".ccard")).to_have_count(2, timeout=20_000)
    expect(page.locator(".msg.user")).to_have_count(1)
    assert page.evaluate("window.__trails").pop() == "route retrieve generate"
    expect(page.locator("#exbar .chip")).to_have_count(4)          # 첫 턴 뒤에도 예시 줄이 남아 있다
    expect(page.locator("#exbar .chip").first).to_be_enabled()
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

    # 새 대화: 입력칸에 쓰다 만 글도 지운다
    q.fill("쓰다 만 글\n둘째 줄\n셋째 줄")
    tall = q.evaluate("el => el.offsetHeight")
    page.click("#new-chat")
    expect(q).to_have_value("")
    assert q.evaluate("el => el.offsetHeight") < tall              # 높이도 한 줄로 되돌린다
    expect(page.locator("#count")).to_have_text("")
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
    presenter_on(page)                                             # 발표자 모드 켜기 (단추 이름 대화 시작 → 찾기)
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
    expect(page).to_have_url(fake_server.url + "/")                # 발표자 모드에서는 챗봇으로 넘어가지 않는다
    page.reload()
    expect(page.locator("#presenter")).to_be_checked()             # 브라우저에 기억
    expect(page.locator("#go")).to_have_text("찾기")
    page.click(".ptoggle")                                         # 끄면 단추 이름이 바로 돌아온다
    expect(page.locator("#go")).to_have_text("대화 시작")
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
    expect(page.locator(".msg.answer .ans-head")).to_contain_text(CACHE_MARK)       # 저장본 (가짜 Claude 로 만든 것)
    expect(page.locator("#q")).to_have_value("")
    assert nokey_server.fake_requests() == []                     # 키 없는 서버는 아무것도 부르지 않음
    # 이어서 손으로 쓴 질문은 실시간이라 키가 없다는 안내 (회색, 개발 용어 없이, 저장본이 있으니 예시를 가리킨다)
    page.fill("#q", Q2)
    page.press("#q", "Enter")
    nokey = page.locator(".msg.bot.nokey")
    expect(nokey).to_contain_text("답변 서비스가 아직 연결되지 않았어요", timeout=20_000)
    expect(nokey).to_contain_text("아래 예시 질문")
    expect(nokey).not_to_contain_text("API")
    expect(page.locator(".msg.bot.err")).to_have_count(0)
    expect(page.locator("#exbar .chip")).to_have_count(4)          # "아래 예시 질문" 이 가리키는 줄이 보인다
    no_id_in_dom(page)


def test_demo_without_key(nokey_server, page):
    page.goto(nokey_server.url + "/")
    presenter_on(page)
    page.locator("#chips .chip").first.click()                     # 키가 없으니 예시는 저장본
    expect(page.locator(".headline")).to_contain_text(CACHE_MARK, timeout=20_000)
    expect(page.locator(".why-src")).to_have_text("답변: 저장본")   # 발표자 모드 표시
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


# ── e) 데모 모드 → 챗봇 모드 (발표자 모드 꺼짐, 2026-12-07) ──────────
def test_demo_example_chip_goes_to_chat_with_cache(nokey_server, page):
    """키 없는 서버라 저장본 답이 나와야만 카드가 그려진다 (질문 ID 를 잃으면 회색 키 없음 안내가 나옴)."""
    page.goto(nokey_server.url + "/")
    expect(page.locator("#go")).to_have_text("대화 시작")
    ex = nokey_server.get_json("/api/examples")[2]
    page.locator("#chips .chip").nth(2).click()
    expect(page).to_have_url(nokey_server.url + "/chat")           # 주소에 질문 글 · 쿼리가 없다
    expect(page.locator(".msg.answer .ccard").first).to_be_visible(timeout=20_000)
    expect(page.locator(".msg.answer .ans-head")).to_contain_text(CACHE_MARK)       # 저장본
    expect(page.locator(".msg.user")).to_have_count(1)
    expect(page.locator(".msg.user")).to_have_text(ex["question"])
    expect(page.locator(".msg.bot.nokey")).to_have_count(0)
    expect(page.locator("#exbar .chip")).to_have_count(4)
    assert handoff_left(page) is None                              # 읽자마자 지운다
    assert nokey_server.fake_requests() == []
    conv = nokey_server.conversations()[chat_cid(page)]
    assert len(conv["turns"]) == 1 and conv["turns"][0]["question_id"] == ex["question_id"]
    no_id_in_dom(page)


def test_demo_typed_question_goes_to_chat(fake_server, page):
    """손으로 쓴 질문 (Ctrl+Enter) → 챗봇 새 대화의 첫 턴. 앞 대화가 있어도 새 대화로 시작하고, 새로 고침해도 다시 보내지 않는다."""
    page.goto(fake_server.url + "/chat")
    page.fill("#q", "안녕하세요")
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot.routed")).to_be_visible(timeout=20_000)
    old_cid = chat_cid(page)

    page.goto(fake_server.url + "/")
    page.fill("#q", Q1)
    page.press("#q", "Control+Enter")
    expect(page).to_have_url(fake_server.url + "/chat")
    expect(page.locator(".msg.answer .ccard")).to_have_count(2, timeout=20_000)
    expect(page.locator(".msg.user")).to_have_count(1)
    expect(page.locator(".msg.user")).to_have_text(Q1)
    assert page.evaluate("window.__trails").pop() == "route retrieve generate"
    new_cid = chat_cid(page)
    assert new_cid and new_cid != old_cid
    assert handoff_left(page) is None
    assert [t["user"] for t in fake_server.conversations()[new_cid]["turns"]] == [Q1]

    n_req = len(fake_server.fake_requests())
    page.reload()                                                  # 넘긴 질문을 다시 보내지 않고 대화를 복원한다
    expect(page.locator(".msg.answer")).to_have_count(1)
    expect(page.locator(".msg.user")).to_have_count(1)
    assert len(fake_server.fake_requests()) == n_req
    no_id_in_dom(page)


def test_demo_long_input_stays_on_demo(fake_server, page):
    page.goto(fake_server.url + "/")
    page.fill("#q", LONG)
    page.click("#go")                                              # 대화 시작: 넘기기 전에 막는다
    expect(page.locator(".error-box")).to_contain_text("500자까지")
    expect(page).to_have_url(fake_server.url + "/")
    assert handoff_left(page) is None


@pytest.mark.parametrize("width", [1024, 1280])
def test_presenter_switch_does_not_cover_cards(fake_server, page, width):
    page.set_viewport_size({"width": width, "height": 800})
    page.goto(fake_server.url + "/")
    presenter_on(page)
    page.locator("#chips .chip").first.click()
    expect(page.locator(".headline")).to_contain_text("시험용 가짜 답", timeout=20_000)
    page.click(".more-btn")
    expect(page.locator("#results .card")).to_have_count(9)        # 답변 카드 2개 + 더 보기 7개
    page.wait_for_timeout(400)                                     # 빠진 카드가 사라지는 움직임이 끝날 때까지
    assert page.locator(".ptoggle").evaluate("el => getComputedStyle(el).position") != "fixed"
    for y in (0, 400, 10_000):                                     # 맨 위 · 중간 · 맨 아래로 굴려 가며
        page.evaluate(f"window.scrollTo(0, {y})")
        boxes = page.evaluate("""() => {
          const r = (el) => { const b = el.getBoundingClientRect(); return [b.left, b.top, b.right, b.bottom]; };
          return { t: r(document.querySelector('.ptoggle')), cards: [...document.querySelectorAll('#results .card')].map(r) };
        }""")
        tl, tt, tr, tb = boxes["t"]
        for cl, ct, cr, cb in boxes["cards"]:
            assert tr <= cl or cr <= tl or tb <= ct or cb <= tt, f"{width}px 폭에서 발표자 스위치가 카드를 덮음"


# ── f) 챗봇 예시 줄: 대화 도중 예시 → 새 대화 ─────────────────────
def test_chat_example_mid_conversation_starts_new(nokey_server, page):
    page.goto(nokey_server.url + "/chat")
    exs = nokey_server.get_json("/api/examples")
    page.locator(".welcome .exq button").first.click()
    expect(page.locator(".msg.answer .ccard").first).to_be_visible(timeout=20_000)
    cid1 = chat_cid(page)
    expect(page.locator("#exbar")).to_be_visible()
    page.locator("#exbar .chip").nth(1).click()                    # 대화 도중 다른 예시
    page.wait_for_function(f"localStorage.getItem('{CID_KEY}') && localStorage.getItem('{CID_KEY}') !== '{cid1}'")
    expect(page.locator(".msg.answer .ans-head")).to_contain_text("시험용 가짜 답", timeout=20_000)
    expect(page.locator(".msg.user")).to_have_count(1)             # 새 대화의 첫 턴 하나만
    expect(page.locator(".msg.user")).to_have_text(exs[1]["question"])
    cid2 = chat_cid(page)
    convs = nokey_server.conversations()
    assert len(convs[cid1]["turns"]) == 1                          # 앞 대화는 그대로 남는다
    assert len(convs[cid2]["turns"]) == 1 and convs[cid2]["turns"][0]["question_id"] == exs[1]["question_id"]
    assert nokey_server.fake_requests() == []
    no_id_in_dom(page)


# ── g) 키도 저장본도 없는 서버 ─────────────────────────────────
def test_no_key_no_cache_message(nokey_empty_server, page):
    """저장본이 없으면 예시 질문도 답하지 못한다. 회색 안내, 개발 용어 없음, 예시 질문을 가리키지 않음."""
    page.goto(nokey_empty_server.url + "/chat")
    page.locator(".welcome .exq button").first.click()
    nokey = page.locator(".msg.bot.nokey")
    expect(nokey).to_contain_text("답변 서비스가 아직 연결되지 않았어요", timeout=20_000)
    expect(nokey).not_to_contain_text("예시")
    expect(nokey).not_to_contain_text("API")
    expect(page.locator(".msg.bot.err")).to_have_count(0)
    expect(page.locator(".ccard")).to_have_count(0)
    color = nokey.evaluate("el => getComputedStyle(el).color")
    err_color = page.evaluate("""() => { const d = document.createElement('div'); d.className = 'msg bot err';
      document.body.append(d); const c = getComputedStyle(d).color; d.remove(); return c; }""")
    assert color != err_color                                      # 빨간 오류 글이 아니다

    # 데모 모드 예시 칩 → 챗봇: 같은 안내
    page.goto(nokey_empty_server.url + "/")
    page.locator("#chips .chip").first.click()
    expect(page).to_have_url(nokey_empty_server.url + "/chat")
    expect(page.locator(".msg.bot.nokey")).to_contain_text("답변 서비스가 아직 연결되지 않았어요", timeout=20_000)
    expect(page.locator(".msg.bot.nokey")).not_to_contain_text("예시")
    assert nokey_empty_server.conversations() == {}                # 키 없음 턴은 저장하지 않는다


def test_no_key_first_turn_reload_shows_welcome(nokey_empty_server, page):
    """저장되지 않은 첫 턴 (키 없음) 뒤 새로 고침: 대화 ID 를 잊어 404 요청 없이 첫 화면이 된다."""
    chat_gets = []
    page.on("response", lambda r: chat_gets.append(r.status) if "/api/chat/" in r.url else None)
    page.goto(nokey_empty_server.url + "/chat")
    page.fill("#q", Q1)
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot.nokey")).to_be_visible(timeout=20_000)
    assert chat_cid(page) is None
    page.reload()
    expect(page.locator(".welcome .exq button")).to_have_count(4)
    expect(page.locator(".msg")).to_have_count(0)
    page.wait_for_function("document.body.dataset.ready === '1'")
    assert 404 not in chat_gets and chat_gets == []


def test_no_key_second_turn_keeps_conversation(nokey_server, page):
    """앞 턴이 저장된 대화의 2턴째가 키 없음이면 대화 ID 를 지우지 않는다 (새로 고침하면 1턴이 복원됨)."""
    page.goto(nokey_server.url + "/chat")
    page.locator(".welcome .exq button").first.click()
    expect(page.locator(".msg.answer .ccard").first).to_be_visible(timeout=20_000)
    cid = chat_cid(page)
    page.fill("#q", Q2)
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot.nokey")).to_be_visible(timeout=20_000)
    assert chat_cid(page) == cid
    page.reload()
    expect(page.locator(".msg.user")).to_have_count(1)
    expect(page.locator(".msg.answer")).to_have_count(1)


# ── h) 키가 있으면 예시도 실시간 (저장본이 있어도 쓰지 않음, 2026-12-07) ──────
def n_generate(server):
    return sum(r["kind"] == "generate" for r in server.fake_requests())


def test_ready_line_says_examples_live(fake_cached_server, nokey_server):
    """서버 [준비] 줄: 키가 있으면 "예시도 실시간", 키가 없으면 저장본을 쓴다는 말."""
    ready = [l for l in fake_cached_server.log.read_text(errors="replace").splitlines() if l.startswith("[준비]")][-1]
    assert "예시 답변 저장본 4개" in ready and "예시도 실시간" in ready
    ready = [l for l in nokey_server.log.read_text(errors="replace").splitlines() if l.startswith("[준비]")][-1]
    assert "예시 저장본만" in ready and "예시도 실시간" not in ready


def test_demo_example_chip_live_with_key(fake_cached_server, page):
    """발표자 모드 예시 칩 (/api/answer): 저장본이 있어도 가짜 Claude 를 불러 실시간으로 답한다."""
    page.goto(fake_cached_server.url + "/")
    presenter_on(page)
    n0 = n_generate(fake_cached_server)
    page.locator("#chips .chip").first.click()
    headline = page.locator(".headline")
    expect(headline).to_contain_text("시험용 가짜 답", timeout=20_000)
    expect(headline).not_to_contain_text(CACHE_MARK)
    expect(page.locator(".why-src")).to_have_text("답변: 실시간")   # 발표자 모드 표시
    assert n_generate(fake_cached_server) == n0 + 1
    last = [e for e in fake_cached_server.requests_log() if e["event"] == "answer"][-1]
    assert last["source"] == "live" and last["status"] == "ok" and last["question_id"]
    no_id_in_dom(page)


def test_chat_example_button_live_with_key(fake_cached_server, page):
    """챗봇 예시 단추 (첫 턴): 저장본이 있어도 실시간. 분류는 하지 않는다 (검색 → 답변)."""
    page.goto(fake_cached_server.url + "/chat")
    n0 = n_generate(fake_cached_server)
    page.locator(".welcome .exq button").nth(1).click()
    head = page.locator(".msg.answer .ans-head")
    expect(head).to_contain_text("시험용 가짜 답", timeout=20_000)
    expect(head).not_to_contain_text(CACHE_MARK)
    assert n_generate(fake_cached_server) == n0 + 1
    assert page.evaluate("window.__trails").pop() == "retrieve generate"
    last = [e for e in fake_cached_server.requests_log() if e["event"] == "chat"][-1]
    assert last["source"] == "live" and last["status"] == "ok" and last["question_id"]
    no_id_in_dom(page)


def test_demo_chip_to_chat_live_with_key(fake_cached_server, page):
    """발표자 모드가 꺼진 데모 모드 예시 칩 → 챗봇 첫 턴도 실시간."""
    page.goto(fake_cached_server.url + "/")
    expect(page.locator("#go")).to_have_text("대화 시작")
    n0 = n_generate(fake_cached_server)
    page.locator("#chips .chip").nth(2).click()
    expect(page).to_have_url(fake_cached_server.url + "/chat")
    head = page.locator(".msg.answer .ans-head")
    expect(head).to_contain_text("시험용 가짜 답", timeout=20_000)
    expect(head).not_to_contain_text(CACHE_MARK)
    assert n_generate(fake_cached_server) == n0 + 1
    last = [e for e in fake_cached_server.requests_log() if e["event"] == "chat"][-1]
    assert last["source"] == "live" and last["question_id"]
    no_id_in_dom(page)


# ── g) 챗봇 카드의 "상품 정보" 토글 (2026-12-07) ────────────────────
INFO_KEYS = ["protected_type", "maturity_type", "tax_type", "payment_type", "liquidity_conditions", "strategy", "class_list"]
INFO_LABELS = ["원금보장", "만기", "세제혜택", "납입 방식", "중도해지", "투자전략", "클래스 목록"]


def chat_done(server, body):
    """POST /api/chat 의 NDJSON 에서 done 줄의 답."""
    code, raw = server.post("/api/chat", body)
    assert code == 200
    lines = [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]
    done = [l for l in lines if l["type"] == "done"]
    assert len(done) == 1, lines
    return lines[0]["conversation_id"], done[0]


@pytest.mark.parametrize("which", ["fake_server", "nokey_server"])
def test_chat_card_has_same_product_info_as_demo(which, request):
    """챗봇 답 (스트림 done 줄 · GET 복원 · 대화 파일) 의 카드에 데모 모드 카드와 같은 상품 정보 칸이 같은 값으로 온다.
    nokey_server 는 키가 없어 예시 답이 저장본에서 나오는 길."""
    server = request.getfixturevalue(which)
    ex = server.get_json("/api/examples")[0]
    code, raw = server.post("/api/search", {"question": ex["question"], "question_id": ex["question_id"]})
    assert code == 200
    demo = {c["slot"]: c for c in json.loads(raw)["cards"]}
    cid, done = chat_done(server, {"message": ex["question"], "question_id": ex["question_id"]})
    a = done["turn"]["answer"]
    assert a["status"] == "ok" and a["items"] and done["saved"]
    if which == "nokey_server":
        assert CACHE_MARK in a["headline"]                         # 저장본 길
    restored = server.get_json(f"/api/chat/{cid}")["turns"][0]["answer"]
    stored = server.conversations()[cid]["turns"][0]["answer"]
    for got in (a, restored, stored):
        for it in got["items"]:
            for k in INFO_KEYS:
                assert it["card"][k] == demo[it["slot"]][k], (k, it["slot"])
            assert "slot" not in it["card"] and "ltr_score" not in it["card"]   # 발표자 모드 칸은 넣지 않는다
    assert not ID_STRICT.search(json.dumps(stored, ensure_ascii=False))


def test_chat_card_product_info_toggle(fake_server, page):
    page.set_viewport_size({"width": 1024, "height": 800})
    page.goto(fake_server.url + "/chat")
    page.locator(".welcome .exq button").first.click()
    cards = page.locator(".msg.answer .ccard")
    expect(cards).to_have_count(2, timeout=20_000)
    card = cards.first
    pbtn = card.locator(".pinfo-toggle")
    pinfo = card.locator(".pinfo")
    expect(pbtn).to_be_hidden()                                    # 자세히를 펼치기 전에는 안 보인다
    card.locator(".more-toggle").first.click()                     # 자세히
    expect(card.locator(".detail").first).to_contain_text("상품 설명 발췌")
    expect(pbtn).to_be_visible()
    expect(pbtn).to_have_attribute("aria-expanded", "false")
    expect(pinfo).to_be_hidden()                                   # 처음에는 접혀 있다
    # 상품 정보 단추는 자세히 칸의 맨 아래 (이유 · 발췌 · 유의할 점 다음)
    assert card.locator(".cdetail").evaluate("el => el.lastElementChild.classList.contains('pinfo')")
    pbtn.click()
    expect(pbtn).to_have_attribute("aria-expanded", "true")
    expect(pbtn).to_contain_text("상품 정보 접기")
    expect(pinfo).to_be_visible()
    assert pinfo.locator("dt").all_inner_texts() == INFO_LABELS
    strat = pinfo.locator(".row.long dd").first                    # 투자전략: 높이 제한 + 안에서 스크롤 (데모 모드와 같음)
    assert strat.evaluate("el => [getComputedStyle(el).maxHeight, getComputedStyle(el).overflowY]") == ["260px", "auto"]
    text_before = pinfo.inner_text()

    # 1024 폭: 모든 카드의 자세히와 상품 정보를 펼쳐도 가로로 넘치지 않는다
    for i in range(1, cards.count()):
        c = cards.nth(i)
        c.locator(".more-toggle").first.click()
        c.locator(".pinfo-toggle").click()
    expect(page.locator(".pinfo:visible")).to_have_count(2)
    assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
    for i in range(cards.count()):
        assert cards.nth(i).evaluate("el => el.scrollWidth <= el.clientWidth + 1"), f"{i + 1}번째 카드가 가로로 넘침"

    pbtn.click()                                                   # 다시 누르면 접힌다
    expect(pinfo).to_be_hidden()
    expect(pbtn).to_have_attribute("aria-expanded", "false")
    expect(pbtn).to_have_text("상품 정보")

    # 새로 고침 뒤 (서버에서 복원) 에도 같은 토글 · 같은 내용
    page.reload()
    card = page.locator(".msg.answer .ccard").first
    expect(page.locator(".msg.answer .ccard")).to_have_count(2)
    expect(card.locator(".pinfo")).to_be_hidden()
    card.locator(".more-toggle").first.click()
    card.locator(".pinfo-toggle").click()
    expect(card.locator(".pinfo")).to_be_visible()
    assert card.locator(".pinfo").inner_text() == text_before
    card.locator(".pinfo-toggle").click()
    expect(card.locator(".pinfo")).to_be_hidden()
    no_id_in_dom(page)

    # 상품 정보 칸이 없던 때 저장된 대화: 토글을 달지 않고 ("정보 없음" 줄을 늘어놓지 않음) 자세히는 그대로
    conv = fake_server.conversations()[chat_cid(page)]
    old_id = "0" * 31 + "1"
    conv["id"] = old_id
    for t in conv["turns"]:
        for it in t["answer"]["items"]:
            it["card"] = {k: v for k, v in it["card"].items() if k not in INFO_KEYS}
    (fake_server.tmp / "conversations" / f"{old_id}.json").write_text(json.dumps(conv, ensure_ascii=False), encoding="utf-8")
    page.evaluate(f"localStorage.setItem('{CID_KEY}', '{old_id}')")
    page.reload()
    expect(page.locator(".msg.answer .ccard")).to_have_count(2)
    expect(page.locator(".pinfo-toggle")).to_have_count(0)
    page.locator(".msg.answer .ccard").first.locator(".more-toggle").click()
    expect(page.locator(".msg.answer .ccard").first.locator(".detail")).to_contain_text("상품 설명 발췌")


def test_demo_card_detail_unchanged(fake_server, page):
    """데모 모드 카드의 자세히는 그대로: 상품 정보 줄이 바로 (토글 없이) 있고, 답이 오면 맨 위에 발췌."""
    page.goto(fake_server.url + "/")
    presenter_on(page)
    page.locator("#chips .chip").first.click()
    expect(page.locator(".headline")).to_contain_text("시험용 가짜 답", timeout=20_000)
    card = answer_cards(page).first
    detail = card.locator(".detail")
    expect(detail).to_be_hidden()
    card.locator(".more-toggle").click()
    expect(detail).to_be_visible()
    assert detail.locator("dt").all_inner_texts() == ["상품 설명 발췌"] + INFO_LABELS
    expect(page.locator(".pinfo-toggle")).to_have_count(0)
