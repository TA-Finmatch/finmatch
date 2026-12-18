"""finmatch 데모 서버 (FastAPI). 검색과 답변은 팀 RAG 파이프라인 (저장소 rag/) 을 쓴다. 화면은 static/ 에 있다.

실행:  web/run.sh   (자세한 것은 web/README.md)
맥 안에서만 열린다 (127.0.0.1). API 키는 서버 환경변수 (ANTHROPIC_API_KEY) 에만 있고 화면으로 가지 않는다.

화면 두 개 (맨 위 메뉴의 탭):
  /      데모 모드: 질문 하나 → 카드 10개 → 답변
  /chat  챗봇 모드: 대화를 이어 가며 묻는다. 대화는 서버가 web/conversations/<대화 ID>.json 에 둔다

데모 모드 흐름 (질문 하나):
  1. POST /api/search  {question, question_id?} → 검색 (약 0.1초). 카드 10개 (앞 3개가 답변 대상) + ticket.
  2. POST /api/answer  {ticket} → 같은 검색 결과로 분류 → Claude 답변 → 검증 (약 10초, 검색은 다시 하지 않음).
     키가 있으면 예시 질문도 늘 실시간이다. 키가 없을 때만 예시 질문의 저장본 (rag_answers_cache.jsonl) 을 돌려주고,
     저장본도 없으면 status=no_key. 서버는 저장본을 읽기만 한다 (실시간 답을 써 넣지 않음).
챗봇 모드 흐름 (턴 하나):
  POST /api/chat {conversation_id?, message, question_id?} → NDJSON 한 줄씩:
     {"type":"start","conversation_id"} → {"type":"stage","stage":"route"|"retrieve"|"generate"} … → {"type":"done","turn"} 또는 {"type":"error"}
     팀 P.handle(질문, history) 를 스레드에서 돌린다 (기다리는 동안 다른 요청을 막지 않음). 키가 없고 첫 턴이 예시 질문일 때만 데모 모드 저장본을 쓴다.
  GET  /api/chat/{대화 ID} → 저장된 턴 (다시 열었을 때 화면 복원)
화면으로 가는 모든 JSON 은 safety.scrub 을 거친다 (상품 ID → "이 상품").
기록: 서버 기록 (server.log) 에는 상태 · 개수 · 시간만, 요청별 분류 · 검증 · 비용 · 시간은 rag_requests.jsonl. 질문 · 답변 글은 적지 않는다.
"""
import json
import os
import queue
import secrets
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import rag_bridge as rb   # rag/pipeline.py 를 먼저 불러온다
import conversations as cv
import safety

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
CONV_DIR = Path(os.environ.get("FINMATCH_CONV_DIR", HERE / "conversations"))
PREVIEW_LEN = 40     # 발표자 모드 질문 목록에 보여 줄 앞부분 글자 수
MAX_TICKETS = 64     # 답변을 기다리는 검색 결과를 몇 개까지 들고 있을지 (오래된 것부터 버림)

S = {}


class Ticket:
    def __init__(self, item, dataset_qid, r):
        self.item, self.dataset_qid, self.r = item, dataset_qid, r
        self.lock = threading.Lock()     # 같은 검색에 답변을 두 번 만들지 않게 (두 번 누르거나 다시 시도)
        self.result = None               # 한 번 만든 화면용 답 (ok · routed 만 들고 있음)


TICKETS: "OrderedDict[str, Ticket]" = OrderedDict()
TICKETS_LOCK = threading.Lock()


@asynccontextmanager
async def lifespan(app):
    secs = rb.start(verbose=False)
    D = rb.State.P.retriever.D
    S["test_list"] = [{"question_id": q["question_id"], "preview": q["question"][:PREVIEW_LEN]} for q in D.test]
    S["examples"] = [{"question_id": qid, "title": f"예시 {n}", "question": rb.dataset_question(qid)["question"]}
                     for n, qid in enumerate(rb.EXAMPLE_IDS, 1) if rb.dataset_question(qid) is not None]
    S["cache"] = rb.AnswerCache()
    S["has_key"] = rb.has_key()
    S["store"] = cv.Store(CONV_DIR)
    key_msg = ("가짜 Claude (시험용, FINMATCH_FAKE_CLAUDE=1) · 예시도 실시간 (저장본 안 씀)" if rb.State.fake
               else "있음 · 예시도 실시간 (저장본 안 씀)" if S["has_key"]
               else "없음 (답변 없이 검색 · 예시 저장본만)" if len(S["cache"]) else "없음 (키가 없어 검색 (카드) 만 돼요)")
    print(f"[준비] RAG 파이프라인 준비 {secs:.1f}초 · 상품 {len(D.corpus):,}개 · test 질문 {len(D.test)}개 · "
          f"예시 {len(S['examples'])}개 · 예시 답변 저장본 {len(S['cache'])}개 · API 키 {key_msg}", flush=True)
    yield
    S.clear()


class AssetFiles(StaticFiles):
    """화면 파일 (js · css · html) 은 매번 바뀌었는지 묻게 한다 (서버를 바꿔 띄운 뒤 옛 파일을 쓰지 않게). 글꼴은 그대로."""

    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        if path.endswith((".js", ".css", ".html")):
            resp.headers["Cache-Control"] = "no-cache"
        return resp


app = FastAPI(title="finmatch 데모", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", AssetFiles(directory=STATIC), name="static")

NO_STORE = {"Cache-Control": "no-store"}
NO_CACHE = {"Cache-Control": "no-cache"}


def send(obj, status_code=200):
    """화면으로 가는 JSON 은 모두 여기로: 상품 ID 마지막 검사 + 저장 금지 머리말."""
    return JSONResponse(safety.scrub(obj), status_code=status_code, headers=NO_STORE)


def ndjson_line(obj):
    return (json.dumps(safety.scrub(obj), ensure_ascii=False) + "\n").encode("utf-8")


class SearchBody(BaseModel):
    question: str = Field(max_length=2000)
    question_id: str | None = Field(default=None, max_length=32)


class AnswerBody(BaseModel):
    ticket: str = Field(max_length=64)


class ChatBody(BaseModel):
    conversation_id: str | None = Field(default=None, max_length=64)
    message: str = Field(max_length=2000)
    question_id: str | None = Field(default=None, max_length=32)


# ── 화면 ─────────────────────────────────────────────────────
@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers=NO_CACHE)


@app.get("/chat")
def chat_page():
    return FileResponse(STATIC / "chat.html", headers=NO_CACHE)


@app.get("/api/status")
def status():
    """답변을 만들 수 있는지 (키 · 가짜 Claude). 키 값은 보내지 않는다."""
    return send({"has_key": S["has_key"], "fake": rb.State.fake})


@app.get("/api/examples")
def examples():
    return send(S["examples"])


@app.get("/api/test-questions")
def test_questions():
    return send(S["test_list"])


@app.get("/api/test-questions/{qid}")
def test_question(qid: str):
    q = rb.dataset_question(qid)
    if q is None:
        raise HTTPException(404, "없는 질문 ID 예요")
    return send({"question_id": qid, "question": q["question"]})


# ── 데모 모드 ────────────────────────────────────────────────
@app.post("/api/search")
def search(body: SearchBody):
    """검색만 (약 0.1초). 고른 test 질문을 고치지 않았으면 질문 ID 로 검색한다 (길이 한도 없음).
    손으로 쓴 질문은 rb.MAX_QUESTION_CHARS 자까지."""
    question = body.question.strip()
    if not question:
        raise HTTPException(400, "질문이 비어 있어요")
    item, dataset_qid = rb.resolve_item(question, body.question_id)
    if dataset_qid is None and len(question) > rb.MAX_QUESTION_CHARS:
        print(f"[검색] 거절 · 길이 {len(question)}자 > {rb.MAX_QUESTION_CHARS}자", flush=True)
        raise HTTPException(413, f"질문은 {rb.MAX_QUESTION_CHARS}자까지 쓸 수 있어요. 지금 {len(question)}자예요.")
    r = rb.search(item)
    ticket = secrets.token_hex(12)
    with TICKETS_LOCK:
        TICKETS[ticket] = Ticket(item, dataset_qid, r)
        while len(TICKETS) > MAX_TICKETS:
            TICKETS.popitem(last=False)
    rb.log_event(event="search", ticket=ticket[:6], kind=r["kind"], question_id=dataset_qid, q_len=len(question),
                 n_cards=len(r["all"]), retrieve_s=r["timing"]["retrieve_s"])
    print(f"[검색] {r['kind']} · 카드 {len(r['all'])}개 · {r['timing']['retrieve_s']:.2f}초", flush=True)
    return send(rb.browser_search(ticket, r, dataset_qid))


@app.post("/api/answer")
def answer(body: AnswerBody):
    """같은 검색 결과로 답변을 만든다. 평범한 def 라서 스레드에서 돈다 (10초 기다리는 동안 다른 요청을 막지 않음).
    순서: 이미 만든 답 → 키가 있으면 실시간 (분류 → Claude 답변 → 검증, 예시 질문도) → 키가 없으면 예시 저장본 → 없으면 no_key.
    돌려주는 status: ok · routed (추천 요청이 아님, message 만) · no_key · error. 모두 200 으로 보낸다."""
    with TICKETS_LOCK:
        tk = TICKETS.get(body.ticket)
    if tk is None:
        raise HTTPException(404, "검색 결과가 만료됐어요. 다시 찾아 주세요.")
    with tk.lock:
        if tk.result is not None:
            return send(tk.result)
        r, t0 = tk.r, time.time()
        base = dict(event="answer", ticket=body.ticket[:6], kind=r["kind"], question_id=tk.dataset_qid)

        # 1) 키가 없을 때만 예시 저장본: 데이터셋 질문 (분류 없이 바로 답변하는 길) 만. 키가 있으면 예시도 실시간
        if not S["has_key"] and tk.dataset_qid:
            key = rb.cache_key(r["question"], r["context"])
            rec = S["cache"].get(key)
            if rec is not None:
                res = rb.answer_from_generation(r, rec["generation"])
                out = rb.browser_answer(res, r, "cache")
                tk.result = out if out["status"] == "ok" else None
                rb.log_event(**base, status=out["status"], source="cache", cache_key=key[:12], **rb.log_summary(res))
                print(f"[답변] 저장본 · {out['status']} · 추천 {len(out.get('items', []))}개", flush=True)
                return send(out)

        # 2) 키가 없으면 부르지 않는다 (gen.client 가 SystemExit 을 낸다)
        if not S["has_key"]:
            rb.log_event(**base, status="no_key", source="none")
            print("[답변] 키 없음 · 답변 생략", flush=True)
            return send(rb.browser_unavailable("no_key", rb.MSG_NO_KEY))

        # 3) 실시간
        try:
            res = rb.answer_live(tk.item, r)
        except BaseException as e:   # noqa: BLE001  (SystemExit 포함. 네트워크 오류는 rag 코드가 잡지 않는다)
            if isinstance(e, KeyboardInterrupt):
                raise
            rb.log_event(**base, status="error", source="live", error=type(e).__name__, elapsed_s=round(time.time() - t0, 2))
            print(f"[답변] 오류 {type(e).__name__}", flush=True)
            return send(rb.browser_unavailable("error", rb.MSG_ERROR))
        out = rb.browser_answer(res, r, "live")
        if out["status"] in ("ok", "routed"):
            tk.result = out
        rb.log_event(**base, status=out["status"], source="live", elapsed_s=round(time.time() - t0, 2), **rb.log_summary(res))
        print(f"[답변] 실시간 · {out['status']} · 추천 {len(out.get('items', []))}개 · {time.time() - t0:.1f}초", flush=True)
        return send(out)


# ── 챗봇 모드 ────────────────────────────────────────────────
@app.get("/api/chat/{cid}")
def chat_load(cid: str):
    """저장된 대화를 돌려준다 (다시 열었을 때 복원). pending = 지금 답을 만들고 있는 질문 (없으면 null)."""
    if not cv.valid_id(cid):
        raise HTTPException(400, "대화 ID 모양이 잘못됐어요")
    conv = S["store"].load(cid)
    pending = S["store"].pending(cid)
    if conv is None:
        if pending is not None:                       # 첫 턴을 만드는 중 (아직 파일이 없음)
            return send(dict(conversation_id=cid, turns=[], pending=pending))
        raise HTTPException(404, "대화를 찾지 못했어요")
    turns = [dict(user=t.get("user", ""), answer=t.get("answer") or {}) for t in conv["turns"]]
    return send(dict(conversation_id=cid, turns=turns, pending=pending))


@app.post("/api/chat")
def chat(body: ChatBody):
    """턴 하나. 검사 (빈 글 · 길이 · 대화 ID · 대화 길이 · 동시 턴) 에 걸리면 JSON 오류, 통과하면 NDJSON 스트림."""
    store = S["store"]
    text = body.message.strip()
    if not text:
        raise HTTPException(400, "질문이 비어 있어요")
    if body.conversation_id is not None and not cv.valid_id(body.conversation_id):
        raise HTTPException(400, "대화 ID 모양이 잘못됐어요")
    cid = body.conversation_id if body.conversation_id and store.load(body.conversation_id) is not None else cv.new_id()

    if not store.begin(cid, text):
        raise HTTPException(409, cv.MSG_BUSY)
    try:
        conv = store.load(cid) or dict(store.new(), id=cid)
        first = not conv["turns"]
        qid = body.question_id if first else None        # 예시 질문 ID 는 첫 턴에만 (분류 없이 검색 · 답변. 키가 없으면 저장본도 찾음)
        _, dataset_qid = rb.resolve_item(text, qid)
        if dataset_qid is None and len(text) > rb.MAX_QUESTION_CHARS:
            print(f"[대화] 거절 · 길이 {len(text)}자 > {rb.MAX_QUESTION_CHARS}자", flush=True)
            raise HTTPException(413, f"질문은 {rb.MAX_QUESTION_CHARS}자까지 쓸 수 있어요. 지금 {len(text)}자예요.")
        if not store.room_left(conv):
            raise HTTPException(409, cv.MSG_TOO_LONG)
    except BaseException:
        store.end(cid)
        raise

    events = queue.Queue()
    threading.Thread(target=_chat_worker, args=(store, conv, text, qid, events), daemon=True).start()

    def stream():
        yield ndjson_line({"type": "start", "conversation_id": cid})
        while True:
            ev = events.get()
            if ev is None:
                return
            yield ndjson_line(ev)

    return StreamingResponse(stream(), media_type="application/x-ndjson",
                             headers={**NO_STORE, "X-Accel-Buffering": "no"})


def _chat_worker(store, conv, text, qid, events):
    """스레드 하나에서 턴 하나를 끝까지. 화면이 끊겨도 끝까지 돌고 저장한다. 끝나면 반드시 None 을 넣고 대화를 풀어 준다."""
    cid, t0 = conv["id"], time.time()
    n_turn = len(conv["turns"]) + 1
    base = dict(event="chat", conversation=cid[:6], turn=n_turn, question_id=qid, q_len=len(text))
    try:
        res, source = rb.chat_turn(text, conv["history"], qid, S["cache"],
                                   on_stage=lambda name: events.put({"type": "stage", "stage": name}))
        if res is None:                                       # 키도 저장본도 없음: 저장하지 않는다
            payload = rb.chat_unavailable(source, len(S["cache"]))     # 저장본 개수는 지금 값 (파일이 바뀌면 다시 읽음)
            rb.log_event(**base, status=source, source="none")
            events.put({"type": "done", "saved": False, "turn": {"user": text, "answer": payload}})
            print(f"[대화] {n_turn}턴 · 키 없음 · 답변 생략", flush=True)
            return
        payload = safety.scrub(rb.browser_chat(res, source))
        saved = payload["status"] in ("ok", "routed")         # 오류 턴은 남기지 않는다 (다시 시도할 수 있게)
        if saved:
            conv["turns"].append(dict(ts=cv.now(), user=text, question_id=qid, answer=payload))
            conv["history"] = rb.next_history(conv["history"], res)
            store.save(conv)
        rb.log_event(**base, status=payload["status"], source=source, elapsed_s=round(time.time() - t0, 2),
                     **rb.log_summary(res))
        events.put({"type": "done", "saved": saved, "turn": {"user": text, "answer": payload}})
        print(f"[대화] {n_turn}턴 · {source} · {payload['status']} · 추천 {len(payload.get('items', []))}개 · "
              f"{time.time() - t0:.1f}초", flush=True)
    except BaseException as e:   # noqa: BLE001  (SystemExit 포함)
        rb.log_event(**base, status="error", error=type(e).__name__, elapsed_s=round(time.time() - t0, 2))
        print(f"[대화] {n_turn}턴 · 오류 {type(e).__name__}", flush=True)
        events.put({"type": "error", "message": rb.MSG_ERROR})
    finally:
        store.end(cid)
        events.put(None)
