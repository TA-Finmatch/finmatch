"""데모 서버와 precompute_rag.py 가 같이 쓰는 RAG 연결부.

팀 RAG 코드 (저장소 rag/) 는 고치지 않고 불러 쓴다. 여기서 하는 일:
  * Pipeline 을 한 번만 만들고 데워 둔다 (start). 단계 알림을 내는 작은 하위 클래스 (StagedPipeline) 를 쓴다.
  * 데모 모드 검색: P.retriever.search(k=100) 한 번으로 후보 100개를 묶은 순서를 받아, 앞 10개를 카드로, 앞 3개만 답변 문맥으로 쓴다 (search).
    클래스만 다른 상품 묶기는 k 와 상관없이 후보 100개 전체에 똑같이 하므로 앞 3개 (members 포함) 는 P.retrieve 와 같다.
  * 데모 모드 답변: P.handle() 은 검색을 다시 하므로 부르지 않고, handle() 과 같은 순서 (분류 → 답변) 를 저장한 검색 결과로 밟는다 (answer_live).
  * 챗봇 모드: 팀 P.handle(item, history=...) 를 그대로 부른다 (chat_turn). 단계 (분류 → 검색 → 답변) 가 시작될 때마다
    on_stage 로 알려서 화면이 실제 진행을 따라간다. history 는 대화 파일에 두고 pipeline.history_turn 으로 덧붙인다.
    첫 턴이 예시 질문이고 키가 없을 때만 데모 모드와 같은 저장본 · 열쇠를 쓴다. 키가 있으면 예시도 늘 실시간이다.
  * 예시 답변 저장본 (rag_answers_cache.jsonl): 키가 없을 때만 쓰는 대체 수단 (2026-12-07 진우님 결정). 서버는 읽기만 하고,
    실시간 답을 써 넣지 않는다 (쓰는 것은 precompute_rag.py 뿐). 열쇠 = Claude 에 보내는 요청 전체 (모델 · 지시문 · 스키마 · effort · 질문 · 문맥) 의 해시.
    저장하는 것은 모델 원답 (generation) 이고, 검증 · 위험 안내 (rag/verify.py) 는 꺼낼 때마다 새로 돌린다.
  * 화면에 보낼 JSON 은 허용한 칸만 골라 만든다 (browser_*). 상품 ID · 정답 ID · 제외 이유 원문은 보내지 않는다.
    마지막 검사 (상품 ID 를 "이 상품" 으로) 는 server.py 가 safety.scrub 으로 모든 응답에 한 번 더 한다.
  * FINMATCH_FAKE_CLAUDE=1 이면 실제 API 대신 fake_claude.FakeClient 를 끼운다 (시험용, 돈이 들지 않음).

주의: 옛 scratch/demo/verify.py (검색 점검 스크립트) 와 rag/verify.py 이름이 같았다. 그래서 rag 경로를 맨 앞에 넣고
pipeline 을 먼저 불러온 뒤, rag 모듈은 pipeline.ver · pipeline.gen · pipeline.ctx · pipeline.rt 로만 쓴다.
"""
import hashlib
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("FINMATCH_ROOT", HERE.parent))
sys.path.insert(0, str(REPO / "rag"))
import pipeline as pl  # noqa: E402  (rag/pipeline.py)

gen, ver, ctx, rt = pl.gen, pl.ver, pl.ctx, pl.rt

K_ANSWER = 3                 # 답변 문맥에 넣는 상품 수 (팀 기본값)
TOP_N = 10                   # 화면 카드 수 (앞 3개 + 더 보기 7개)
MAX_QUESTION_CHARS = 500     # 손으로 쓴 질문 길이 한도 (데이터셋 질문을 고치지 않고 쓸 때는 적용하지 않음)
CACHE_FORMAT = 1             # 저장본 모양을 바꾸면 올린다 (열쇠에 들어가므로 옛 저장본은 자동으로 안 맞게 됨)
CACHE_PATH = Path(os.environ.get("FINMATCH_RAG_CACHE", HERE / "rag_answers_cache.jsonl"))
LOG_PATH = Path(os.environ.get("FINMATCH_RAG_LOG", HERE / "rag_requests.jsonl"))

# 예시 버튼에 놓을 test 질문 (화면에 놓을 순서 그대로). 버튼 이름은 "예시 1" ~ "예시 4".
EXAMPLE_IDS = ["VA-06931", "VA-07023", "VA-06817", "VA-06668"]
# 서버 준비 때 데우기용으로 한 번 검색하는 문장 (데이터셋 질문이 아닌 아무 일반 문장)
WARM_QUESTION = "매달 조금씩 넣어 둘 만한 상품이 있을까요"

MSG_NO_KEY = "답변 서비스가 아직 연결되지 않았어요. 찾은 상품만 먼저 보여 드려요."
# 챗봇 키 없음 안내 (회색 글). 미리 만든 예시 답이 있으면 예시 질문을 가리키고, 하나도 없으면 가리키지 않는다
MSG_NO_KEY_CHAT = "답변 서비스가 아직 연결되지 않았어요. 지금은 아래 예시 질문에만 답할 수 있어요."
MSG_NO_KEY_CHAT_NONE = "답변 서비스가 아직 연결되지 않았어요. 지금은 질문에 답을 드릴 수 없어요."
MSG_ERROR = "지금은 답변을 만들지 못했어요. 잠시 뒤 다시 시도해 주세요."
ID_RE = re.compile(r"\bU\d{5}\b")


# ── 준비 ─────────────────────────────────────────────────────
class State:
    P = None
    fake = False                     # FINMATCH_FAKE_CLAUDE=1 로 가짜 Claude 를 끼웠는지
    lock = threading.Lock()          # 검색 (임베딩 · 재순위) 은 한 번에 하나씩. Claude 호출은 잠그지 않는다


_tls = threading.local()             # 지금 이 스레드의 단계 알림 함수 (챗봇 턴마다 따로)


def _stage(name):
    cb = getattr(_tls, "on_stage", None)
    if cb is not None:
        cb(name)


class StagedPipeline(pl.Pipeline):
    """팀 Pipeline 과 똑같이 돌되, 분류 · 검색 · 답변이 시작될 때 지금 스레드의 on_stage 를 부른다.
    검색은 데모 모드 검색과 같은 자물쇠 (State.lock) 안에서 한다 (임베딩 · 재순위를 두 스레드가 같이 쓰지 않게)."""

    def route(self, item, history=None):
        if isinstance(item, str) and item not in self.retriever.test_pos and item not in self.retriever.val_pos:
            _stage("route")
        return super().route(item, history)

    def retrieve(self, items):
        _stage("retrieve")
        with State.lock:
            return super().retrieve(items)

    def answer(self, r):
        _stage("generate")
        return super().answer(r)


def fake_enabled():
    return os.environ.get("FINMATCH_FAKE_CLAUDE") == "1"


def start(verbose=False):
    """Pipeline 을 한 번 만들고 데운다. FINMATCH_FAKE_CLAUDE=1 이면 가짜 Claude 를 끼운다. 반환: 걸린 초."""
    t0 = time.time()
    State.P = StagedPipeline(k=K_ANSWER, verbose=verbose)
    State.P.warm_up()
    # 손으로 쓴 질문의 첫 검색이 느리지 않게 (형태소 분석 · 임베딩 · 재순위를 한 번씩 돌려 둔다). 결과는 버린다
    search(WARM_QUESTION)
    if fake_enabled():
        import fake_claude
        State.P._client = fake_claude.FakeClient()
        State.fake = True
    return time.time() - t0


def has_key():
    """답변을 만들 수 있으면 True (가짜 Claude 를 끼웠거나 API 키가 있음).
    FINMATCH_NO_KEY=1 이면 키가 있어도 없는 것처럼 군다 (시험용 끄개. .env 도 읽지 않는다)."""
    if State.fake:
        return True
    if os.environ.get("FINMATCH_NO_KEY") == "1":
        return False
    gen.load_dotenv_file()           # 저장소 루트 .env 가 있으면 읽는다 (환경변수가 우선)
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def dataset_question(qid):
    """평가 질문 (test.jsonl) 이면 그 질문 dict, 아니면 None."""
    R = State.P.retriever
    i = R.test_pos.get(qid) if qid else None
    return R.D.test[i] if i is not None else None


def resolve_item(question, question_id=None):
    """화면에서 온 질문을 검색 입력으로. 고른 평가 질문의 글을 고치지 않았으면 질문 ID 를 넘긴다
    (받아 둔 임베딩을 쓰고 분류를 건너뛴다. precompute_rag.py 와 같은 열쇠가 나오려면 꼭 ID 여야 한다).
    반환: (item, dataset_qid 또는 None)"""
    q = dataset_question(question_id)
    if q is not None and q["question"].strip() == question.strip():
        return question_id, question_id
    return question.strip(), None


# ── 검색 ─────────────────────────────────────────────────────
def search(item):
    """반환: P.answer 에 그대로 넣을 수 있는 r (question, kind, top=앞 3개, context, timing) + 화면용 all (앞 10개) + 묶음 순위."""
    P = State.P
    t0 = time.time()
    with State.lock:
        res = P.retriever.search([item], k=100)[0]          # 후보 100개 전체를 묶은 순서 (정답 순위 계산용)
    t1 = time.time()
    groups = res["top"]
    r = dict(question_id=res["question_id"], question=res["question"], kind=res["kind"],
             reference_unit_ids=res["reference_unit_ids"], top=groups[:K_ANSWER])
    r["context"] = ctx.build_context(r["top"])
    r["timing"] = dict(retrieve_s=round(t1 - t0, 3))
    r["all"] = groups[:TOP_N]
    r["groups"] = groups
    return r


# ── 답변 저장본 ──────────────────────────────────────────────
def cache_key(question, context, model=gen.MODEL):
    params = gen.request_params(question, context, model)
    blob = json.dumps(dict(format=CACHE_FORMAT, params=params), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class AnswerCache:
    """한 줄에 저장본 하나 (덧붙이기만 함). 마지막 줄이 깨져 있어도 그 줄만 건너뛴다.
    파일이 바뀌면 (크기 · 수정 시각) 다음 조회 때 다시 읽으므로, 서버를 켠 채 precompute_rag.py 를 돌려도 된다."""

    def __init__(self, path=CACHE_PATH):
        self.path = Path(path)
        self._sig, self._d, self.bad_lines = None, {}, 0
        self._lock = threading.Lock()

    def _reload(self):
        try:
            st = self.path.stat()
            sig = (st.st_size, st.st_mtime_ns)
        except FileNotFoundError:
            sig = None
        if sig == self._sig:
            return
        d, bad = {}, 0
        if sig is not None:
            # 바이트로 읽어 줄마다 따로 푼다. 마지막 줄이 한글 글자 중간에서 끊겨도 (UnicodeDecodeError) 그 줄만 깨진 줄로 센다.
            # str.splitlines() 는 U+2028 같은 글자에서도 줄을 나누므로 쓰지 않고 b"\n" 으로만 나눈다.
            with open(self.path, "rb") as f:
                raw = f.read()
            for line in raw.split(b"\n"):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line.decode("utf-8"))
                    d[rec["key"]] = rec
                except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError):
                    bad += 1
        self._sig, self._d, self.bad_lines = sig, d, bad

    def get(self, key):
        with self._lock:
            self._reload()
            return self._d.get(key)

    def __len__(self):
        with self._lock:
            self._reload()
            return len(self._d)

    def add(self, rec):
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            lead = ""
            if self.path.exists() and self.path.stat().st_size:
                with open(self.path, "rb") as f:          # 앞 줄이 줄바꿈 없이 끊겼으면 새 줄에서 시작한다
                    f.seek(-1, os.SEEK_END)
                    lead = "" if f.read(1) == b"\n" else "\n"
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(lead + json.dumps(rec, ensure_ascii=False) + "\n")
            self._sig = None


def cache_record(key, r, g):
    return dict(key=key, format=CACHE_FORMAT, question_id=r.get("question_id"), model=gen.MODEL,
                prompt_version=gen.PROMPT_VERSION, effort=gen.EFFORT, k=K_ANSWER,
                created=time.strftime("%Y-%m-%dT%H:%M:%S"), generation=g)


def answer_from_generation(r, g, timing_extra=None):
    """저장한 모델 원답 g 로 P.answer() 와 같은 모양의 결과를 만든다 (검증 · 위험 안내는 지금 코드로 새로)."""
    t0 = time.time()
    a, rep = ver.verify(g.get("answer"), r["top"])
    timing = dict(r.get("timing", {}), verify_s=round(time.time() - t0, 3), **(timing_extra or {}))
    return dict(generation=g, answer=a, verification=rep, text=ver.render(a), cost_usd=0.0, timing=timing)


# ── 실시간 답변 (P.handle 과 같은 순서) ─────────────────────────
def answer_live(item, r):
    """P.handle(item) 과 같은 일을 저장한 검색 결과 r 로 한다 (대화 기록 없음 → 검색 질문 = 입력 그대로).
    반환: handle() 과 같은 모양의 dict. 키가 없으면 부르기 전에 막아야 한다 (gen.client 가 SystemExit 을 낸다)."""
    P = State.P
    ro = P.route(item)                                     # 데이터셋 질문 ID 는 None (분류하지 않음)
    if ro and ro["category"] != "recommend":
        return dict(kind="새 질문", input=item, question=item, route=ro, routed=True, text=ro["reply"],
                    cost_usd=ro["cost_usd"], timing=dict(route_s=ro["route_s"], **r["timing"]))
    out = dict(r)
    out["input"] = item
    if ro:
        out["route"] = ro
        out["timing"] = dict(route_s=ro["route_s"], **r["timing"])
    out.update(P.answer(out))
    if ro:
        out["cost_usd"] = round(out["cost_usd"] + ro["cost_usd"], 6)
    return out


# ── 챗봇 모드 턴 하나 (팀 P.handle 을 그대로) ────────────────────
def chat_turn(text, history, question_id=None, cache=None, on_stage=None):
    """고객 말 text 하나를 처리한다. history: 이 대화의 이전 기록 [{"role", "text"}] (오래된 것부터, pipeline 이 최근 5턴만 씀).
    on_stage(name): 단계가 시작될 때 부른다 (route → retrieve → generate). 이 함수를 부른 스레드에서만 쓰인다.
    키가 있으면 (가짜 Claude 포함) 예시 질문도 저장본을 보지 않고 실시간으로 만든다.
    키가 없을 때만, 첫 턴이 고치지 않은 예시 · test 질문 (question_id) 이면 데모 모드와 같은 저장본을 찾는다.
    반환: (res, source). res 는 handle() 모양 (input = 고객이 쓴 글, history_turn 에 그대로 넣을 수 있음).
          source = cache | live. 키도 저장본도 없으면 (None, "no_key")."""
    _tls.on_stage = on_stage
    try:
        item, dataset_qid = resolve_item(text, question_id) if not history else (text.strip(), None)
        if dataset_qid:
            # 데이터셋 질문은 분류하지 않는다 (handle 과 같음). 검색 → 답변 (키가 있으면 실시간, 없으면 저장본)
            _stage("retrieve")
            r = search(dataset_qid)
            res = dict(r)
            if has_key():
                res.update(State.P.answer(r))
                source = "live"
            else:
                rec = cache.get(cache_key(r["question"], r["context"])) if cache is not None else None
                if rec is None:
                    return None, "no_key"
                _stage("generate")
                res.update(answer_from_generation(r, rec["generation"]))
                source = "cache"
            res["input"] = text.strip()
            return res, source
        if not has_key():
            return None, "no_key"
        return State.P.handle(item, history=list(history or [])), "live"
    finally:
        _tls.on_stage = None


def next_history(history, res):
    """대화형 모드 (pipeline.interactive) 와 같은 방식으로 이번 턴을 덧붙이고 최근 MAX_TURNS 턴만 남긴다."""
    return (list(history or []) + pl.history_turn(res))[-2 * rt.MAX_TURNS:]


# ── 화면에 보낼 JSON (허용한 칸만) ────────────────────────────
_strip_ids = getattr(ver, "strip_ids_text", None)   # fix/verify-id-regex 브랜치의 rag/verify.py 에만 있다 (ID → '이 상품', 조사도 고침)


def _clean(s):
    """화면 글에 상품 ID 가 남지 않게 한 번 더 지운다 (verify 가 이미 지우지만, 허용 칸만 골라도 혹시 몰라서).
    rag/verify.py 에 strip_ids_text 가 있으면 그것을 쓰고, 없으면 예전처럼 verify.ID_RE 로 지운다.
    어느 쪽이든 마지막 검사는 server.py 의 safety.scrub (더 엄격한 패턴) 이 모든 응답에 한 번 더 한다."""
    if not isinstance(s, str):
        return s
    return (_strip_ids(s) if _strip_ids else ver.ID_RE.sub("", s)).strip()


def product_info(t):
    """카드 "자세히" 의 상품 정보 칸 (원금보장 · 만기 · 세제혜택 · 납입 방식 · 중도해지 · 투자전략 · 클래스 목록).
    데모 모드 카드 (card) 와 챗봇 카드 (chat_card) 가 같이 쓴다 (화면은 common.js 의 FM.productInfoRows 로 같이 그린다).
    클래스 목록은 같은 조건으로 묶은 상품들의 클래스를 모은 것 (t["classes"]). 상품 ID 는 넣지 않는다."""
    p = t["product"]
    return dict(
        protected_type=p.get("protected_type"), maturity_type=p.get("maturity_type"),
        tax_type=ctx.yes_no(p.get("tax_type")), payment_type=p.get("payment_type"),
        liquidity_conditions=p.get("liquidity_conditions"), strategy=p.get("strategy"),
        class_list=list(t.get("classes") or []),
    )


def card(slot, t):
    """검색 결과 한 묶음을 카드로. slot = 검색 순위 (1~10). 상품 ID 는 넣지 않는다."""
    p = t["product"]
    return dict(
        slot=slot, fund_name=p["fund_name"], account=ctx.account_label(p),
        product_type=p.get("product_type"), investment_type=p.get("investment_type"),
        risk_grade=p.get("risk_grade"), **product_info(t),
        ltr_score=t.get("ltr_score"), stage1_rank=t.get("stage1_rank"),   # 발표자 모드 작은 글
    )


def presenter_info(r, dataset_qid):
    """발표자 모드: 정답 상품이 몇 위인지 (상품 ID 없이 순위 · 이름만)."""
    if not dataset_qid:
        return None
    gold = list(dict.fromkeys(r.get("reference_unit_ids") or []))
    rank_of = {}
    for n, t in enumerate(r["groups"], 1):
        for m in t.get("members", [t["unit_id"]]):
            rank_of.setdefault(m, n)
    gold_slots = sorted({rank_of[g] for g in gold if g in rank_of and rank_of[g] <= TOP_N})
    D = State.P.retriever.D
    missed = []
    for g in gold:
        rk = rank_of.get(g)
        if rk is not None and rk <= TOP_N:
            continue
        i = D.upos.get(g)
        missed.append(dict(rank=rk, fund_name=D.corpus[i]["fund_name"] if i is not None else None))
    missed.sort(key=lambda m: m["rank"] or 10**9)
    seen_names = set()                                   # 같은 묶음에 든 정답 여러 개는 한 번만
    uniq = []
    for m in missed:
        k = (m["rank"], m["fund_name"])
        if k not in seen_names:
            seen_names.add(k)
            uniq.append(m)
    return dict(question_id=dataset_qid, n_gold=len(gold),
                n_hit_answer=sum(1 for g in gold if rank_of.get(g, 10**9) <= K_ANSWER),
                gold_slots=gold_slots, n_groups=len(r["groups"]), missed=uniq)


def browser_search(ticket, r, dataset_qid):
    cards = [card(n, t) for n, t in enumerate(r["all"], 1)]
    pres = presenter_info(r, dataset_qid)
    if pres:
        for c in cards:
            c["is_gold"] = c["slot"] in pres["gold_slots"]
    return dict(ticket=ticket, cards=cards, n_answer=len(r["top"]), search_seconds=r["timing"]["retrieve_s"],
                n_units=len(State.P.retriever.D.corpus), presenter=pres, risk_notice=[ver.RISK_NOTICE])


def browser_answer(res, r, source):
    """handle() 모양의 결과 → 화면용. status: ok | routed | error."""
    if res.get("routed"):
        return dict(status="routed", source=source, message=_clean(res.get("text") or ""), risk_notice=[ver.RISK_NOTICE])
    a = res.get("answer")
    if a is None:
        return dict(status="error", source=source, message=MSG_ERROR, risk_notice=[ver.RISK_NOTICE])
    slot_of = {}
    for n, t in enumerate(r["top"], 1):
        for m in t.get("members", [t["unit_id"]]):
            slot_of[m] = n
    items = []
    for rec in a.get("recommendations", []):
        n = slot_of.get(rec["product_id"])
        if n is None:
            continue
        items.append(dict(slot=n, reasons=[_clean(x) for x in rec.get("reasons", []) if x],
                          caution=_clean(rec.get("caution") or ""), excerpt=_clean(rec.get("excerpt") or "")))
    kept = {it["slot"] for it in items}
    return dict(status="ok", source=source, headline=_clean(a.get("headline") or ""),
                has_suitable=bool(a.get("has_suitable")) and bool(items), items=items,
                dropped=[n for n in range(1, len(r["top"]) + 1) if n not in kept],
                common_cautions=[_clean(x) for x in a.get("common_cautions", []) if x],
                risk_notice=[_clean(x) for x in a.get("risk_notice") or [ver.RISK_NOTICE]])


def browser_unavailable(status, message):
    return dict(status=status, source="none", message=message, risk_notice=[ver.RISK_NOTICE])


def chat_card(t):
    """챗봇 말풍선 안의 작은 카드: 이름 · 가입 구분 · 유형 · 위험등급 + "상품 정보" 토글에 넣을 칸 (product_info, 데모 모드 카드와 같은 칸).
    상품 ID 와 발표자 모드 칸 (검색 순위 · 점수) 은 넣지 않는다. 대화 파일의 화면용 턴에도 이대로 저장돼 다시 열 때 그대로 그린다."""
    p = t["product"]
    return dict(fund_name=p["fund_name"], account=ctx.account_label(p), product_type=p.get("product_type"),
                investment_type=p.get("investment_type"), risk_grade=p.get("risk_grade"), **product_info(t))


def browser_chat(res, source):
    """챗봇 턴 결과 → 화면용. status: ok (상품 카드 말풍선. items 가 비면 글 말풍선) | routed (글 말풍선) | error."""
    if res.get("routed"):
        return dict(status="routed", source=source, message=_clean(res.get("text") or ""))
    a = res.get("answer")
    if a is None:
        return dict(status="error", source=source, message=MSG_ERROR)
    by_id = {}
    for n, t in enumerate(res["top"], 1):
        for m in t.get("members", [t["unit_id"]]):
            by_id[m] = (n, t)
    items = []
    for rec in a.get("recommendations", []):
        hit = by_id.get(rec["product_id"])
        if hit is None:
            continue
        n, t = hit
        items.append(dict(slot=n, card=chat_card(t), reasons=[_clean(x) for x in rec.get("reasons", []) if x],
                          caution=_clean(rec.get("caution") or ""), excerpt=_clean(rec.get("excerpt") or "")))
    return dict(status="ok", source=source, headline=_clean(a.get("headline") or ""),
                has_suitable=bool(a.get("has_suitable")) and bool(items), items=items,
                common_cautions=[_clean(x) for x in a.get("common_cautions", []) if x],
                risk_notice=[_clean(x) for x in a.get("risk_notice") or [ver.RISK_NOTICE]])


def chat_unavailable(status, n_cached=0):
    """키 없음 · 오류 턴의 화면용 답. n_cached = 지금 저장본 개수 (0 이면 예시 질문을 가리키지 않는다)."""
    if status != "no_key":
        return dict(status=status, source="none", message=MSG_ERROR)
    return dict(status=status, source="none", message=MSG_NO_KEY_CHAT if n_cached else MSG_NO_KEY_CHAT_NONE)


# ── 요청 기록 (rag_requests.jsonl, 화면에는 보내지 않음) ────────
_log_lock = threading.Lock()


def log_event(**rec):
    """질문 글 · 상품 글 · 답변 글은 적지 않는다. 분류 · 검증 · 비용 · 시간 · 상태만."""
    rec = dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), **rec)
    with _log_lock, open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def log_summary(res):
    """handle() 모양의 결과에서 기록할 칸만."""
    out = dict(cost_usd=res.get("cost_usd"), timing=res.get("timing"))
    ro = res.get("route")
    if ro:
        out["route"] = dict(category=ro.get("category"), error=ro.get("error"), cost_usd=ro.get("cost_usd"),
                            route_s=ro.get("route_s"))
    rep = res.get("verification")
    if rep:
        out["verification"] = dict(ok=rep.get("ok"), unknown_ids=rep.get("unknown_ids"),
                                   excerpt_found=rep.get("excerpt_found"), excerpt_total=rep.get("excerpt_total"),
                                   n_ids_in_text=len(rep.get("ids_in_text") or []), not_mentioned=rep.get("not_mentioned"))
    g = res.get("generation")
    if g:
        out["generation"] = dict(error=g.get("error"), stop_reason=g.get("stop_reason"), usage=g.get("usage"),
                                 model=g.get("model"), request_id=g.get("request_id"))
    a = res.get("answer")
    if a is not None:
        out["n_recommended"] = len(a.get("recommendations", []))
        out["has_suitable"] = a.get("has_suitable")
    return out
