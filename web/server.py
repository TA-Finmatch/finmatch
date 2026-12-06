"""finmatch 데모 서버 (FastAPI). 검색과 답변은 팀 RAG 파이프라인 (저장소 rag/) 을 쓴다. 화면은 static/ 의 한 장짜리 페이지다.

실행:  cd scratch/demo && ./run.sh   (또는 .venv/bin/uvicorn server:app --host 127.0.0.1 --port 8501)
맥 안에서만 열린다 (127.0.0.1). API 키는 서버 환경변수 (ANTHROPIC_API_KEY) 에만 있고 화면으로 가지 않는다.

흐름 (질문 하나):
  1. POST /api/search  {question, question_id?} → 검색 (약 0.1초). 카드 10개 (앞 3개가 답변 대상) + ticket.
  2. POST /api/answer  {ticket} → 같은 검색 결과로 분류 → Claude 답변 → 검증 (약 10초, 검색은 다시 하지 않음).
     예시 질문은 저장본 (rag_answers_cache.jsonl) 이 있으면 바로 돌려준다. 키가 없으면 status=no_key.
기록: 서버 기록 (server.log) 에는 상태 · 개수 · 시간만, 요청별 분류 · 검증 · 비용 · 시간은 rag_requests.jsonl. 질문 · 답변 글은 적지 않는다.
"""
import secrets
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import rag_bridge as rb   # rag/pipeline.py 를 먼저 불러온다 (옛 verify.py 와 이름이 겹치지 않게)

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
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
    print(f"[준비] RAG 파이프라인 준비 {secs:.1f}초 · 상품 {len(D.corpus):,}개 · test 질문 {len(D.test)}개 · "
          f"예시 {len(S['examples'])}개 · 예시 답변 저장본 {len(S['cache'])}개 · "
          f"API 키 {'있음' if S['has_key'] else '없음 (답변 없이 검색만)'}", flush=True)
    yield
    S.clear()


app = FastAPI(title="finmatch 데모", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=STATIC), name="static")

NO_STORE = {"Cache-Control": "no-store"}


class SearchBody(BaseModel):
    question: str = Field(max_length=2000)
    question_id: str | None = Field(default=None, max_length=32)


class AnswerBody(BaseModel):
    ticket: str = Field(max_length=64)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/examples")
def examples():
    return S["examples"]


@app.get("/api/test-questions")
def test_questions():
    return S["test_list"]


@app.get("/api/test-questions/{qid}")
def test_question(qid: str):
    q = rb.dataset_question(qid)
    if q is None:
        raise HTTPException(404, "없는 질문 ID 예요")
    return {"question_id": qid, "question": q["question"]}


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
    ticket = secrets.token_urlsafe(12)
    with TICKETS_LOCK:
        TICKETS[ticket] = Ticket(item, dataset_qid, r)
        while len(TICKETS) > MAX_TICKETS:
            TICKETS.popitem(last=False)
    rb.log_event(event="search", ticket=ticket[:6], kind=r["kind"], question_id=dataset_qid, q_len=len(question),
                 n_cards=len(r["all"]), retrieve_s=r["timing"]["retrieve_s"])
    print(f"[검색] {r['kind']} · 카드 {len(r['all'])}개 · {r['timing']['retrieve_s']:.2f}초", flush=True)
    return JSONResponse(rb.browser_search(ticket, r, dataset_qid), headers=NO_STORE)


@app.post("/api/answer")
def answer(body: AnswerBody):
    """같은 검색 결과로 답변을 만든다. 평범한 def 라서 스레드에서 돈다 (10초 기다리는 동안 다른 요청을 막지 않음).
    순서: 이미 만든 답 → 예시 저장본 → 키 확인 → 실시간 (분류 → Claude 답변 → 검증).
    돌려주는 status: ok · routed (추천 요청이 아님, message 만) · no_key · error. 모두 200 으로 보낸다."""
    with TICKETS_LOCK:
        tk = TICKETS.get(body.ticket)
    if tk is None:
        raise HTTPException(404, "검색 결과가 만료됐어요. 다시 찾아 주세요.")
    with tk.lock:
        if tk.result is not None:
            return JSONResponse(tk.result, headers=NO_STORE)
        r, t0 = tk.r, time.time()
        base = dict(event="answer", ticket=body.ticket[:6], kind=r["kind"], question_id=tk.dataset_qid)

        # 1) 예시 저장본: 데이터셋 질문 (분류 없이 바로 답변하는 길) 만
        if tk.dataset_qid:
            key = rb.cache_key(r["question"], r["context"])
            rec = S["cache"].get(key)
            if rec is not None:
                res = rb.answer_from_generation(r, rec["generation"])
                out = rb.browser_answer(res, r, "cache")
                tk.result = out if out["status"] == "ok" else None
                rb.log_event(**base, status=out["status"], source="cache", cache_key=key[:12], **rb.log_summary(res))
                print(f"[답변] 저장본 · {out['status']} · 추천 {len(out.get('items', []))}개", flush=True)
                return JSONResponse(out, headers=NO_STORE)

        # 2) 키가 없으면 부르지 않는다 (gen.client 가 SystemExit 을 낸다)
        if not S["has_key"]:
            rb.log_event(**base, status="no_key", source="none")
            print("[답변] 키 없음 · 답변 생략", flush=True)
            return JSONResponse(rb.browser_unavailable("no_key", rb.MSG_NO_KEY), headers=NO_STORE)

        # 3) 실시간
        try:
            res = rb.answer_live(tk.item, r)
        except BaseException as e:   # noqa: BLE001  (SystemExit 포함. 네트워크 오류는 rag 코드가 잡지 않는다)
            if isinstance(e, KeyboardInterrupt):
                raise
            rb.log_event(**base, status="error", source="live", error=type(e).__name__, elapsed_s=round(time.time() - t0, 2))
            print(f"[답변] 오류 {type(e).__name__}", flush=True)
            return JSONResponse(rb.browser_unavailable("error", rb.MSG_ERROR), headers=NO_STORE)
        out = rb.browser_answer(res, r, "live")
        if out["status"] in ("ok", "routed"):
            tk.result = out
        rb.log_event(**base, status=out["status"], source="live", elapsed_s=round(time.time() - t0, 2), **rb.log_summary(res))
        print(f"[답변] 실시간 · {out['status']} · 추천 {len(out.get('items', []))}개 · {time.time() - t0:.1f}초", flush=True)
        return JSONResponse(out, headers=NO_STORE)
