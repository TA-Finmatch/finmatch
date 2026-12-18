"""28단계: Claude API 로 라벨 보강 (LLM 판정). 라벨이 질문당 2~3개뿐이라 빠진 적합 상품을 찾는다.

후보 풀 (TREC 식 pooling): 질문마다 최종 모델 (step12 LTR) 상위 K개 ∪ 기준 모델 (step6 1단계 하이브리드) 상위 K개
    에서 이미 라벨된 단위를 뺀 것. 두 시스템을 섞어야 최종 모델에만 유리한 판정 집합이 되지 않는다.
판정: 질문 + 후보의 상품명·속성 6개 (account_type, product_type, risk_grade, tax_type, maturity_type, payment_type) + strategy
    → 적합 / 애매 / 부적합 + 이유. 모델·프롬프트·effort 는 아래 상수로 고정 (PROMPT_VERSION 으로 기록).
    ※ Claude Opus 5.5 는 temperature 를 받지 않는다 (보내면 400). 그래서 재현성은 고정 모델·고정 프롬프트·
      구조화 출력 (JSON 스키마) 으로 맞추고, 같은 판정을 다시 돌리지 않도록 결과를 캐시한다.
    search_text 가 같은 쌍둥이 (class 만 다름) 는 판정 입력이 똑같으므로 한 번만 묻고 결과를 복사한다.
실행은 Message Batches API (50% 가격, 보통 1시간 안에 끝남).

사용 (저장소 루트에서. 키는 저장소 루트 .env 의 ANTHROPIC_API_KEY=, 없으면 환경변수):
  pip install anthropic
  python experiments/archive/step28_llm_judge.py pool --split dev --n 100      # 후보 풀 → out/step28/pool_dev100.csv (API 안 씀)
  python experiments/archive/step28_llm_judge.py estimate --tag dev100         # 입력 토큰 수 측정 (count_tokens, 무료) + 비용 추정
  python experiments/archive/step28_llm_judge.py smoke --tag dev100 --m 5      # 일반 API 로 5쌍만 바로 판정해 보기 (출력 확인용)
  python experiments/archive/step28_llm_judge.py submit --tag dev100           # 배치 제출 (판정 안 된 쌍만)
  python experiments/archive/step28_llm_judge.py collect --tag dev100          # 상태 확인, 끝났으면 결과 저장 → judgments_dev100.csv
  python experiments/archive/step28_llm_judge.py retry --tag dev100            # 실패 (errored/expired/refusal/파싱 실패) 만 다시 제출
  python experiments/archive/step28_llm_judge.py report --tag dev100           # 판정 분포·실제 비용·전체 규모 비용 추정
"""
import argparse, csv, hashlib, json, random, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "v3"
EXP = ROOT / "experiments"
OUT = EXP / "out" / "step28"

# ── 고정 설정 (바꾸면 PROMPT_VERSION 도 올릴 것) ─────────────────────────────
MODELS = {"opus": "claude-opus-5-5", "sonnet": "claude-sonnet-5-5", "haiku": "claude-haiku-5-5"}
PRICES = {"opus": (4.00, 20.00), "sonnet": (2.00, 10.00), "haiku": (0.10, 0.50)}   # $/1M (입력, 출력), 표준 가격
MODEL_KEY = "haiku"         # --model 로 바꿈. 판정 캐시·결과 파일은 모델별로 따로 저장
MODEL = MODELS[MODEL_KEY]
EFFORT = "medium"           # Opus 5.5 기본값. thinking 은 항상 켜져 있고 effort 로만 깊이를 조절한다
MAX_TOKENS = 4000           # thinking + JSON 답. 판정 하나에 충분
PROMPT_VERSION = "v1"
PRICE = {"input": PRICES[MODEL_KEY][0], "output": PRICES[MODEL_KEY][1]}   # 배치는 50%
BATCH_DISCOUNT = 0.5

CAND_FILES = {               # split → (최종 모델, 기준 모델)
    "dev": ("candidates_step12_dev.jsonl", "candidates_step6_dev.jsonl"),
    "test": ("candidates_step12_test.jsonl", "candidates_step6_test.jsonl"),
}
LABELS = ["적합", "애매", "부적합"]

SYSTEM = """당신은 한국 공모펀드 상품을 잘 아는 투자 상담 전문가입니다. 고객 질문 하나와 후보 펀드 하나가 주어지면, 이 펀드가 질문에 대한 '추천 상품 목록'에 들어갈 만한지 판정합니다.

판정 기준
- 적합: 질문에 명시된 조건(위험 감수 수준, 상품 유형, 만기·중도환매, 세제혜택, 납입 방식, 연금·퇴직연금 등 계좌 성격, 투자 목적·테마·지역)을 어기는 것이 없고, 투자 목적과 전략이 맞아서 전문가가 정답 목록에 함께 넣을 만한 상품.
- 애매: 명백히 어기는 조건은 없지만 핵심 조건 일부가 부분적으로만 맞거나, 주어진 정보로 판단하기 어렵거나, 추천은 가능하나 더 맞는 상품이 분명히 있을 법한 경우.
- 부적합: 질문의 명시 조건을 하나 이상 어기거나 (예: 낮은 위험을 원하는데 1~2등급, 만기 없는 상품을 원하는데 만기형, 연금 계좌를 원하는데 일반 펀드), 투자 목적·테마가 맞지 않는 상품.

주의
- 위험등급은 1등급이 가장 위험하고 6등급이 가장 안전합니다.
- 질문에 언급되지 않은 속성은 판정 근거로 삼지 마세요.{extra}
- 상품명에 붙은 클래스(A, C-e, 퇴직연금 등)는 같은 펀드의 수수료 종류입니다. 질문이 연금·퇴직연금 계좌를 원할 때만 의미가 있습니다.
- reason 은 한국어 1~2문장으로, 판정을 가른 조건을 구체적으로 적으세요."""

# v2: 가입 제한 상품 규칙 추가 (사람 판정 200쌍에서 가입 제한 18쌍 모두 사람=부적합, v1 Sonnet 은 14쌍을 애매로 봄)
V2_EXTRA = """
- 단, 고객은 일반 개인 투자자입니다. 가입 구분이 '가입 제한' (기관·법인·고액, 랩·특정금전신탁, 사원복지연기금, 계열사 자금, 시드 등) 인 상품은 일반 개인이 가입할 수 없으므로, 질문이 그 가입 자격을 명시하지 않았다면 다른 조건이 맞더라도 부적합입니다."""
SYSTEMS = {"v1": SYSTEM.format(extra=""), "v2": SYSTEM.format(extra=V2_EXTRA)}
SYSTEM = SYSTEMS[PROMPT_VERSION]

SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "label": {"type": "string", "enum": LABELS},
    },
    "required": ["reason", "label"],
    "additionalProperties": False,
}


# ── 데이터 ────────────────────────────────────────────────────────────────
def rj(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_corpus():
    return {d["unit_id"]: d for d in rj(DATA / "corpus.jsonl")}


def load_questions(split):
    qs = rj(DATA / ("test.jsonl" if split == "test" else "validation.jsonl"))
    if split == "dev":
        dev = set((EXP / "splits" / "dev_ids.txt").read_text().split())
        qs = [q for q in qs if q["question_id"] in dev]
    return {q["question_id"]: q for q in qs}


def _st(d, key):
    m = re.search(key + r": ([^.]*)\.", d.get("search_text") or "")
    return m.group(1) if m else None


def render_candidate(d):
    """판정 입력 (후보 쪽). 같은 글이면 같은 판정 → 해시로 중복 제거."""
    acct = _st(d, "가입 구분") or d["account_type"]
    risk = _st(d, "위험등급") or f"{d['risk_grade']}등급"
    tax = {"유": "있음", "무": "없음"}.get(d["tax_type"], d["tax_type"])
    return (f"상품명: {d['fund_name']}\n"
            f"가입 구분 (account_type): {acct}\n"
            f"상품 유형 (product_type): {d['product_type']}\n"
            f"위험등급 (risk_grade): {risk}\n"
            f"세제혜택 (tax_type): {tax}\n"
            f"만기 (maturity_type): {d['maturity_type']}\n"
            f"납입 방식 (payment_type): {d['payment_type']}\n"
            f"투자전략 (strategy): {d.get('strategy') or '(정보 없음)'}")


def user_content(question, cand_text):
    return f"<질문>\n{question}\n</질문>\n\n<후보 상품>\n{cand_text}\n</후보 상품>\n\n이 후보 상품을 판정하세요."


def request_params(question, cand_text):
    return dict(
        model=MODEL, max_tokens=MAX_TOKENS, system=SYSTEM,
        output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": user_content(question, cand_text)}],
    )


def custom_id(qid, cand_text):
    h = hashlib.sha1((PROMPT_VERSION + MODEL + cand_text).encode()).hexdigest()[:12]
    return f"{qid}__{h}"          # ^[A-Za-z0-9_-]{1,64}$


def pool_path(tag): return OUT / f"pool_{tag}.csv"
def _sfx(): return MODEL_KEY + ("" if PROMPT_VERSION == "v1" else "_" + PROMPT_VERSION)   # 모델·프롬프트별로 파일 분리
def judg_path(tag): return OUT / f"judgments_{tag}_{_sfx()}.csv"
def raw_path(tag): return OUT / f"raw_{tag}_{_sfx()}.jsonl"          # 배치 결과 원본 (custom_id 단위, 누적)
def state_path(tag): return OUT / f"batches_{tag}_{_sfx()}.json"


def read_csv(p):
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(p, rows, fields):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


# ── 1. 후보 풀 ────────────────────────────────────────────────────────────
def cmd_pool(a):
    C = load_corpus(); Q = load_questions(a.split)
    fin_f, base_f = CAND_FILES[a.split]
    fin = {r["question_id"]: r["unit_ids"] for r in rj(EXP / "out" / fin_f)}
    base = {r["question_id"]: r["unit_ids"] for r in rj(EXP / "out" / base_f)}
    qids = sorted(q for q in Q if q in fin and q in base)
    if a.n and a.n < len(qids):
        qids = sorted(random.Random(a.seed).sample(qids, a.n))
    rows = []
    for qid in qids:
        gold = set(Q[qid]["reference_unit_ids"])
        rf = {u: i + 1 for i, u in enumerate(fin[qid][:a.k])}
        rb = {u: i + 1 for i, u in enumerate(base[qid][:a.k])}
        units = [u for u in dict.fromkeys(list(rf) + list(rb)) if u not in gold]
        for u in units:
            ct = render_candidate(C[u])
            rows.append(dict(question_id=qid, query_type=Q[qid].get("query_type", ""), unit_id=u,
                             fund_name=C[u]["fund_name"], rank_final=rf.get(u, ""), rank_base=rb.get(u, ""),
                             custom_id=custom_id(qid, ct)))
    tag = a.tag or f"{a.split}{a.n or 'all'}"
    write_csv(pool_path(tag), rows, list(rows[0]))
    n_req = len({r["custom_id"] for r in rows})
    print(f"질문 {len(qids)}개, 후보 쌍 {len(rows)}개 (질문당 {len(rows) / len(qids):.1f}), "
          f"쌍둥이 중복 뺀 요청 {n_req}개 → {pool_path(tag).relative_to(ROOT)}")
    print(f"출처: 최종만 {sum(1 for r in rows if r['rank_final'] and not r['rank_base'])}, "
          f"기준만 {sum(1 for r in rows if r['rank_base'] and not r['rank_final'])}, "
          f"둘 다 {sum(1 for r in rows if r['rank_final'] and r['rank_base'])}")


# ── 공통: 풀 → 요청 ───────────────────────────────────────────────────────
def build_requests(tag):
    """custom_id → params (쌍둥이는 하나로 합침)."""
    C = load_corpus()
    pool = read_csv(pool_path(tag))
    Q = {q["question_id"]: q for f in ("validation.jsonl", "test.jsonl") for q in rj(DATA / f)}
    reqs = {}
    for r in pool:
        ct = render_candidate(C[r["unit_id"]])
        cid = r["custom_id"] = custom_id(r["question_id"], ct)   # 모델이 바뀌면 id 도 바뀜 (풀 CSV 의 id 는 Opus 기준)
        if cid not in reqs:
            reqs[cid] = request_params(Q[r["question_id"]]["question"], ct)
    return pool, reqs


def load_raw(tag):
    """custom_id → 마지막 결과 레코드."""
    res = {}
    if raw_path(tag).exists():
        for r in rj(raw_path(tag)):
            res[r["custom_id"]] = r
    return res


def ok(r):
    return r is not None and r.get("status") == "succeeded" and r.get("label") in LABELS


def load_dotenv_file(path=ROOT / ".env"):
    """저장소 루트 .env 의 KEY=VALUE 를 환경변수로 넣는다. 이미 설정된 환경변수가 우선."""
    import os
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        v = v.strip().strip('"').strip("'")
        if k and v and not os.environ.get(k):
            os.environ[k] = v


def client():
    import os, anthropic
    load_dotenv_file()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit(f"ANTHROPIC_API_KEY 가 없습니다. {ROOT / '.env'} 에 ANTHROPIC_API_KEY=... 를 넣거나 환경변수로 설정하세요.")
    return anthropic.Anthropic()   # .env 또는 환경변수의 ANTHROPIC_API_KEY


def parse_message(msg):
    """Message → (label, reason, status)."""
    if msg.stop_reason == "refusal":
        return None, "", "refusal"
    if msg.stop_reason == "max_tokens":
        return None, "", "max_tokens"
    text = next((b.text for b in msg.content if b.type == "text"), "")
    try:
        d = json.loads(text)
        if d.get("label") in LABELS:
            return d["label"], d.get("reason", ""), "succeeded"
    except json.JSONDecodeError:
        pass
    return None, text[:300], "parse_error"


def usage_dict(msg):
    u = msg.usage
    return dict(input_tokens=u.input_tokens, output_tokens=u.output_tokens,
                cache_read_input_tokens=getattr(u, "cache_read_input_tokens", 0) or 0)


def append_raw(tag, recs):
    with open(raw_path(tag), "a", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ── 2. 비용 추정 (count_tokens, 무료) ─────────────────────────────────────
def cmd_estimate(a):
    pool, reqs = build_requests(a.tag)
    cl = client()
    ids = sorted(reqs)
    sample = random.Random(0).sample(ids, min(a.m, len(ids)))
    toks = []
    for cid in sample:
        p = reqs[cid]
        r = cl.messages.count_tokens(model=p["model"], system=p["system"], messages=p["messages"])
        toks.append(r.input_tokens)
    avg_in = sum(toks) / len(toks)
    n = len(reqs)
    cost_in = n * avg_in / 1e6 * PRICE["input"] * BATCH_DISCOUNT
    print(f"요청 {n}개, 표본 {len(toks)}개 평균 입력 {avg_in:.0f} 토큰 → 입력 비용 ${cost_in:.2f} (배치 가격)")
    for out_tok in (300, 800, 1500):
        c = n * out_tok / 1e6 * PRICE["output"] * BATCH_DISCOUNT
        print(f"  출력(thinking 포함) 평균 {out_tok} 토큰이면 출력 ${c:.2f}, 합계 ${cost_in + c:.2f}")
    print("실제 출력 길이는 smoke 나 파일럿 report 로 확인하세요.")


# ── 3. 몇 쌍 바로 판정 (일반 API) ─────────────────────────────────────────
def cmd_smoke(a):
    pool, reqs = build_requests(a.tag)
    raw = load_raw(a.tag)
    todo = [c for c in sorted(reqs) if not ok(raw.get(c))][:a.m]
    cl = client(); recs = []
    for cid in todo:
        msg = cl.messages.create(**reqs[cid])
        lab, rea, st = parse_message(msg)
        rec = dict(custom_id=cid, status=st, label=lab, reason=rea, via="sync", **usage_dict(msg))
        recs.append(rec)
        print(f"{cid}  {st}  {lab}  in={rec['input_tokens']} out={rec['output_tokens']}  {rea}")
    append_raw(a.tag, recs)
    print("※ 일반 API 가격 (배치의 2배). 결과는 raw 에 저장돼 submit 때 다시 묻지 않는다.")


# ── 4. 배치 제출 / 수거 / 재시도 ───────────────────────────────────────────
def load_state(tag):
    return json.loads(state_path(tag).read_text()) if state_path(tag).exists() else {"batches": []}


def submit(tag, only=None):
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    pool, reqs = build_requests(tag)
    raw = load_raw(tag)
    st = load_state(tag)
    pending = {c for b in st["batches"] if not b.get("collected") for c in b["custom_ids"]}
    todo = [c for c in sorted(reqs) if not ok(raw.get(c)) and c not in pending and (only is None or c in only)]
    if not todo:
        print("제출할 요청 없음 (전부 판정됐거나 진행 중인 배치에 있음)."); return
    cl = client()
    for i in range(0, len(todo), 10000):     # 배치당 최대 100,000개 / 256MB. 여유 있게 나눔
        chunk = todo[i:i + 10000]
        b = cl.messages.batches.create(requests=[
            Request(custom_id=c, params=MessageCreateParamsNonStreaming(**reqs[c])) for c in chunk])
        st["batches"].append(dict(id=b.id, created=time.strftime("%Y-%m-%d %H:%M:%S"), custom_ids=chunk,
                                  model=MODEL, effort=EFFORT, prompt_version=PROMPT_VERSION))
        print(f"배치 {b.id} 제출: {len(chunk)}개")
    state_path(tag).write_text(json.dumps(st, ensure_ascii=False, indent=1))
    print(f"상태 확인: python experiments/archive/step28_llm_judge.py collect --tag {tag}")


def cmd_submit(a):
    submit(a.tag)


def cmd_collect(a):
    st = load_state(a.tag)
    cl = client(); changed = False
    for b in st["batches"]:
        if b.get("collected"):
            continue
        while True:
            info = cl.messages.batches.retrieve(b["id"])
            rc = info.request_counts
            print(f"{b['id']}: {info.processing_status}  처리중 {rc.processing} 성공 {rc.succeeded} "
                  f"오류 {rc.errored} 만료 {rc.expired} 취소 {rc.canceled}")
            if info.processing_status == "ended" or not a.wait:
                break
            time.sleep(60)
        if info.processing_status != "ended":
            continue
        recs = []
        for r in cl.messages.batches.results(b["id"]):
            t = r.result.type
            if t == "succeeded":
                lab, rea, s = parse_message(r.result.message)
                recs.append(dict(custom_id=r.custom_id, status=s, label=lab, reason=rea, via=b["id"],
                                 **usage_dict(r.result.message)))
            else:
                err = getattr(getattr(r.result, "error", None), "type", "") if t == "errored" else ""
                recs.append(dict(custom_id=r.custom_id, status=t, label=None, reason=str(err), via=b["id"]))
        append_raw(a.tag, recs)
        b["collected"] = True; changed = True
        print(f"  → {Counter(r['status'] for r in recs)}")
    if changed:
        state_path(a.tag).write_text(json.dumps(st, ensure_ascii=False, indent=1))
    write_judgments(a.tag)


def cmd_retry(a):
    pool, reqs = build_requests(a.tag)
    raw = load_raw(a.tag)
    failed = {c for c in reqs if c in raw and not ok(raw[c])}
    print(f"실패 {len(failed)}개: {Counter(raw[c]['status'] for c in failed)}")
    if failed:
        submit(a.tag, only=failed)


# ── 5. 판정 CSV ───────────────────────────────────────────────────────────
JFIELDS = ["question_id", "query_type", "unit_id", "fund_name", "rank_final", "rank_base", "label", "reason",
           "status", "custom_id", "model", "effort", "prompt_version"]


def write_judgments(tag):
    pool, _ = build_requests(tag); raw = load_raw(tag)
    rows = []
    for r in pool:
        x = raw.get(r["custom_id"])
        rows.append(dict(r, label=(x or {}).get("label") or "", reason=(x or {}).get("reason") or "",
                         status=(x or {}).get("status", "not_judged"), model=MODEL, effort=EFFORT,
                         prompt_version=PROMPT_VERSION))
    write_csv(judg_path(tag), rows, JFIELDS)
    c = Counter(r["label"] or r["status"] for r in rows)
    print(f"저장 {judg_path(tag).relative_to(ROOT)}: {dict(c)}")


# ── 6. 보고 ───────────────────────────────────────────────────────────────
def cmd_report(a):
    pool, reqs = build_requests(a.tag); raw = load_raw(a.tag)
    done = [raw[c] for c in reqs if ok(raw.get(c))]
    if not done:
        print("판정 결과 없음."); return
    J = read_csv(judg_path(a.tag))
    nq = len({r["question_id"] for r in J})
    lab = Counter(r["label"] for r in J if r["label"])
    print(f"질문 {nq}개, 후보 쌍 {len(J)}개, 요청 {len(reqs)}개 중 판정 완료 {len(done)}개")
    print("판정 분포 (쌍 기준): " + ", ".join(f"{k} {lab[k]} ({lab[k] / max(1, sum(lab.values())):.1%})" for k in LABELS))
    per_q = defaultdict(Counter)
    for r in J:
        per_q[r["question_id"]][r["label"]] += 1
    print(f"질문당 평균 적합 {sum(c['적합'] for c in per_q.values()) / nq:.2f}, 애매 {sum(c['애매'] for c in per_q.values()) / nq:.2f}")
    for src, f in (("최종 상위", lambda r: r["rank_final"]), ("기준만", lambda r: r["rank_base"] and not r["rank_final"])):
        c = Counter(r["label"] for r in J if f(r) and r["label"])
        print(f"  {src}: 적합 비율 {c['적합'] / max(1, sum(c.values())):.1%} (n={sum(c.values())})")
    it = sum(d.get("input_tokens", 0) for d in done) / len(done)
    ot = sum(d.get("output_tokens", 0) for d in done) / len(done)
    per_req = (it * PRICE["input"] + ot * PRICE["output"]) / 1e6 * BATCH_DISCOUNT
    print(f"요청당 평균 입력 {it:.0f} / 출력 {ot:.0f} 토큰 → 배치 가격 ${per_req:.4f}/요청, 이번 규모 ${per_req * len(reqs):.2f}")
    rq = len(reqs) / nq
    for name, n in (("dev 1,000", 1000), ("validation 6,400", 6400), ("test 801", 801)):
        print(f"  {name} 질문 전체 추정: 요청 약 {rq * n:,.0f}개, ${per_req * rq * n:,.0f}")


def main():
    global MODEL_KEY, MODEL, PRICE, PROMPT_VERSION, SYSTEM
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("pool"); p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--n", type=int, default=100); p.add_argument("--k", type=int, default=20)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--tag")
    for name in ("estimate", "smoke", "submit", "collect", "retry", "report"):
        p = sp.add_parser(name); p.add_argument("--tag", default="dev100")
        if name in ("estimate", "smoke"):
            p.add_argument("--m", type=int, default=30 if name == "estimate" else 5)
        if name == "collect":
            p.add_argument("--wait", action="store_true", help="끝날 때까지 1분마다 확인")
    for p in sp.choices.values():
        p.add_argument("--model", choices=list(MODELS), default=MODEL_KEY, help="판정 모델 (기본 haiku)")
        p.add_argument("--prompt", choices=list(SYSTEMS), default=PROMPT_VERSION, help="프롬프트 버전 (기본 v1)")
    a = ap.parse_args()
    MODEL_KEY, MODEL = a.model, MODELS[a.model]
    PROMPT_VERSION, SYSTEM = a.prompt, SYSTEMS[a.prompt]
    PRICE = {"input": PRICES[MODEL_KEY][0], "output": PRICES[MODEL_KEY][1]}
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
