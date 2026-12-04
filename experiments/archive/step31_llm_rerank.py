"""31단계 시험: 최종 파이프라인 (ft-C → step6 → LightGBM) 의 상위 20개 후보를 Claude 가 보고 최종 3개를 골라 순서를 정한다 (dev100 만).

후보 20개 = candidates_step30_ft-C_dev.jsonl (step30 의 LambdaMART 결과) 상위 20. 후보는 그 순서대로 C01..C20 으로 보여 준다
(검색기의 순서는 참고일 뿐 정답이 아니라고 알려 준다). 후보 글은 step28 과 같은 속성 6개 + 투자전략 앞 300자.
dev100 은 step28 에서 쓴 100문항 (pool_dev100.csv 의 질문). dev 질문만 쓰고 test 는 쓰지 않는다.
판정 모델·effort: Sonnet 5.5, medium. 실행은 Message Batches (50% 가격).

사용 (저장소 루트, 키는 .env 의 ANTHROPIC_API_KEY):
  python experiments/archive/step31_llm_rerank.py estimate            # 무료: 토큰 수 측정 + 비용 추정 + 판정 안 된 후보 수
  python experiments/archive/step31_llm_rerank.py submit              # 비용 발생
  python experiments/archive/step31_llm_rerank.py collect --wait
  python experiments/archive/step31_llm_rerank.py eval                # 원래 라벨·보강 라벨 NDCG@3, P@3, 짝지은 95% 구간, 실제 비용
"""
import argparse, csv, json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 최종 파이프라인 (experiments/)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import step28_llm_judge as j  # noqa: E402

OUT = ROOT / "experiments" / "out"
S31 = OUT / "step31"
K = 20
MODEL_KEY = "sonnet"
MODEL = j.MODELS[MODEL_KEY]
PRICE_IN, PRICE_OUT = j.PRICES[MODEL_KEY]
STRAT_CHARS = 300

SYSTEM = """당신은 한국 공모펀드 상품을 잘 아는 투자 상담 전문가입니다. 고객 질문 하나와 후보 펀드 20개가 주어지면, 질문에 가장 잘 맞는 펀드 3개를 골라 가장 잘 맞는 순서대로 나열합니다.

선택 기준
- 질문에 명시된 조건 (위험 감수 수준, 상품 유형, 만기·중도환매, 세제혜택, 납입 방식, 연금·퇴직연금 등 계좌 성격, 투자 목적·테마·지역) 을 어기지 않고 투자 목적과 전략이 가장 잘 맞는 상품일수록 앞에 둡니다.
- 위험등급은 1등급이 가장 위험하고 6등급이 가장 안전합니다.
- 질문에 언급되지 않은 속성은 판단 근거로 삼지 마세요.
- 상품명에 붙은 클래스 (A, C-e, 퇴직연금 등) 는 같은 펀드의 수수료 종류입니다. 질문이 연금·퇴직연금 계좌를 원할 때만 의미가 있습니다.
- 고객은 일반 개인 투자자입니다. 가입 구분이 '가입 제한' (기관·법인·고액 등) 인 상품은 일반 개인이 가입할 수 없으므로 고르지 마세요.
- 후보는 검색 시스템이 매긴 순서 (C01 이 가장 높음) 로 주어집니다. 참고만 하고, 질문에 더 잘 맞는 상품이 뒤에 있으면 그것을 고르세요.
- 정확히 3개를 서로 다른 후보 번호로 답하세요."""

HINT = "- 후보는 검색 시스템이 매긴 순서 (C01 이 가장 높음) 로 주어집니다. 참고만 하고, 질문에 더 잘 맞는 상품이 뒤에 있으면 그것을 고르세요.\n"
VARIANTS = {
    "v0": {},
    "v1": dict(extra="- 질문 조건이 서로 충돌해 모두 만족하는 상품이 없으면 위험등급 > 상품 유형 > 만기·계좌 성격 > 지역·테마 순서로 지킵니다.\n"),
    "v2": dict(extra="- 질문 조건을 하나라도 어긴 상품은 고르지 않습니다. 조건을 모두 지킨 상품이 3개 미만일 때만 어긴 정도가 가장 작은 상품으로 채웁니다.\n"),
    "v3": dict(extra="- 질문 조건을 어긴 상품은 순위를 낮춥니다. 위험등급이 질문과 한 단계 차이 나는 것은 허용하지만, 그 외 조건 위반은 크게 감점합니다.\n"),
    "v4": dict(hide=True),
}
VARIANT = "v0"


def system_for(v):
    t = SYSTEM
    if VARIANTS[v].get("hide"):
        t = t.replace(HINT, "")
    if VARIANTS[v].get("extra"):
        t = t.replace("- 정확히 3개를", VARIANTS[v]["extra"] + "- 정확히 3개를")
    return t


def sdir():
    return S31 if VARIANT == "v0" else S31 / VARIANT


SCHEMA = {"type": "object", "properties": {"ranking": {"type": "array", "items": {"type": "string"}}}, "required": ["ranking"], "additionalProperties": False}


def cids(n=K):
    return [f"C{i + 1:02d}" for i in range(n)]


def load():
    corpus = j.load_corpus()
    val = {q["question_id"]: q for q in j.rj(j.DATA / "validation.jsonl")}
    qids = sorted({r["question_id"] for r in j.read_csv(j.OUT / "pool_dev100.csv")})
    cand = {r["question_id"]: r["unit_ids"] for r in j.rj(OUT / "candidates_step30_ft-C_dev.jsonl")}
    return corpus, val, qids, cand


def render(d):
    return j.render_candidate(dict(d, strategy=(d.get("strategy") or "")[:STRAT_CHARS]))


def shown(question, units):
    units = list(units)
    if VARIANTS[VARIANT].get("hide"):
        import random; random.Random(question).shuffle(units)
    return units


def request_params(question, units, corpus):
    units = shown(question, units)
    body = "\n\n".join(f"[{c}]\n{render(corpus[u])}" for c, u in zip(cids(len(units)), units))
    return dict(model=MODEL, max_tokens=j.MAX_TOKENS, system=system_for(VARIANT),
                output_config={"effort": j.EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
                messages=[{"role": "user", "content": f"<질문>\n{question}\n</질문>\n\n<후보 상품>\n{body}\n</후보 상품>\n\n질문에 가장 잘 맞는 3개를 순서대로 고르세요."}])


def build():
    corpus, val, qids, cand = load()
    return {q: request_params(val[q]["question"], cand[q][:K], corpus) for q in qids}, qids, cand, val


def judged_labels():
    lab = {}
    for r in j.read_csv(OUT / "step28" / "judgments_dev100_sonnet_v2rule.csv"):
        if r["label"]:
            lab[(r["question_id"], r["unit_id"])] = r["label"]
    extra = OUT / "step28" / "judgments_rr100_sonnet_v2.csv"            # 20위 안인데 판정 안 돼 있던 후보를 따로 판정한 것 (있으면 합친다)
    if extra.exists():
        for r in j.read_csv(extra):
            if r["label"]:
                lab.setdefault((r["question_id"], r["unit_id"]), r["label"])
    return lab


def cmd_estimate(a):
    reqs, qids, cand, val = build()
    lab = judged_labels()
    unj = sum(1 for q in qids for u in cand[q][:K] if u not in set(val[q]["reference_unit_ids"]) and (q, u) not in lab)
    print(f"질문 {len(qids)}개, 후보 상위 {K}개 중 정답이 아니면서 판정 안 된 후보: {unj}개 (top-3 평가에서 부적합으로 친다. eval 이 비율을 보고한다)")
    cl = j.client(); toks = []
    for q in qids[:a.m]:
        p = reqs[q]
        toks.append(cl.messages.count_tokens(model=p["model"], system=p["system"], messages=p["messages"]).input_tokens)
    avg = sum(toks) / len(toks)
    cin = len(qids) * avg / 1e6 * PRICE_IN * j.BATCH_DISCOUNT
    print(f"표본 {len(toks)}개 평균 입력 {avg:,.0f} 토큰 → 입력 ${cin:.2f} (배치 가격)")
    for o in (300, 800, 1500):
        print(f"  출력(thinking 포함) 평균 {o} 토큰이면 출력 ${len(qids) * o / 1e6 * PRICE_OUT * j.BATCH_DISCOUNT:.2f}, 합계 ${cin + len(qids) * o / 1e6 * PRICE_OUT * j.BATCH_DISCOUNT:.2f}")


def cmd_submit(a):
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    sdir().mkdir(parents=True, exist_ok=True)
    st = sdir() / "batch.json"
    if st.exists():
        sys.exit("이미 제출한 배치가 있다: " + st.read_text()[:200])
    reqs, qids, cand, val = build()
    b = j.client().messages.batches.create(requests=[Request(custom_id=q, params=MessageCreateParamsNonStreaming(**reqs[q])) for q in qids])
    st.write_text(json.dumps(dict(id=b.id, created=time.strftime("%Y-%m-%d %H:%M:%S"), n=len(qids), model=MODEL)))
    print(f"배치 {b.id} 제출: {len(qids)}개")


def cmd_collect(a):
    st = json.loads((sdir() / "batch.json").read_text()); cl = j.client()
    while True:
        info = cl.messages.batches.retrieve(st["id"]); rc = info.request_counts
        print(f"{st['id']}: {info.processing_status} 처리중 {rc.processing} 성공 {rc.succeeded} 오류 {rc.errored} 만료 {rc.expired}", flush=True)
        if info.processing_status == "ended" or not a.wait:
            break
        time.sleep(60)
    if info.processing_status != "ended":
        return
    recs = []
    for r in cl.messages.batches.results(st["id"]):
        if r.result.type == "succeeded":
            m = r.result.message
            text = next((b.text for b in m.content if b.type == "text"), "")
            recs.append(dict(question_id=r.custom_id, status="succeeded", stop_reason=m.stop_reason, text=text,
                             input_tokens=m.usage.input_tokens, output_tokens=m.usage.output_tokens))
        else:
            recs.append(dict(question_id=r.custom_id, status=r.result.type))
    (sdir() / "raw.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in recs) + "\n", encoding="utf-8")
    print(f"저장 {len(recs)}건: {sum(r['status'] == 'succeeded' for r in recs)}건 성공")


def ndcg3(top, gold):
    import evaluation as ev
    return ev.ndcg_at_k(top, gold, 3), ev.recall_at_k(top, gold, 3)


def cmd_eval(a):
    sys.path.insert(0, str(ROOT / "evaluation"))
    corpus, val, qids, cand = load()
    lab = judged_labels()
    raw = {r["question_id"]: r for r in map(json.loads, (sdir() / "raw.jsonl").read_text(encoding="utf-8").splitlines())}
    ids = cids()
    llm_top, bad = {}, 0
    for q in qids:
        r, units = raw.get(q), shown(val[q]["question"], cand[q][:K])
        top = []
        try:
            for c in json.loads(r["text"])["ranking"]:
                if c in ids and units[ids.index(c)] not in top:
                    top.append(units[ids.index(c)])
        except Exception:
            pass
        if len(top) < 3:
            bad += 1
        llm_top[q] = (top + [u for u in cand[q][:K] if u not in top])[:3]       # 모자라면 검색 순서로 채운다 (건수를 보고)
    ltr_top = {q: cand[q][:3] for q in qids}
    print("변형:", VARIANT)

    def metrics(tops):
        o_n, o_r, a_p, a_n, unj = [], [], [], [], 0
        for q in qids:
            gold = set(val[q]["reference_unit_ids"])
            n, r = ndcg3(tops[q], gold); o_n.append(n); o_r.append(r)
            rel = [1.0 if u in gold else (1.0 if lab.get((q, u)) == "적합" else 0.0) for u in tops[q]]
            unj += sum(1 for u in tops[q] if u not in gold and (q, u) not in lab)
            a_p.append(sum(rel) / 3)
            import math
            dcg = sum((2.0 if u in gold else (1.0 if lab.get((q, u)) == "적합" else 0.0)) / math.log2(i + 2) for i, u in enumerate(tops[q]))
            allr = sorted([2.0] * len(gold) + [1.0 * (lab.get((q, u)) == "적합") for u in cand[q][:K] if u not in gold and lab.get((q, u)) == "적합"], reverse=True)[:3]
            idcg = sum(g / math.log2(i + 2) for i, g in enumerate(allr))
            a_n.append(dcg / idcg if idcg else 0.0)
        return dict(o_ndcg=np.array(o_n), o_r3=np.array(o_r), a_p3=np.array(a_p), a_ndcg=np.array(a_n), unj=unj)

    m0, m1 = metrics(ltr_top), metrics(llm_top)
    rng = np.random.default_rng(0)
    print(f"dev100 {len(qids)}문항. LLM 응답 파싱 실패·3개 미만 {bad}건 (검색 순서로 채움). 판정 안 된 top-3 후보: LTR {m0['unj']}/300, LLM {m1['unj']}/300")
    print(f"{'지표':<28} {'LTR (ft-C)':>11} {'LLM 재순위':>11} {'차이':>8}  95% 구간 (짝지은 부트스트랩)")
    for k, n in (("o_ndcg", "원래 라벨 NDCG@3"), ("o_r3", "원래 라벨 R@3"), ("a_p3", "보강 라벨 P@3"), ("a_ndcg", "보강 라벨 NDCG@3 (정답2/적합1)")):
        d = m1[k] - m0[k]; bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        print(f"{n:<28} {m0[k].mean():>11.4f} {m1[k].mean():>11.4f} {d.mean():>+8.4f}  [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]  (좋아진 {int((d > 0).sum())}, 나빠진 {int((d < 0).sum())})")
    tin = sum(r.get("input_tokens", 0) for r in raw.values()); tout = sum(r.get("output_tokens", 0) for r in raw.values())
    cost = (tin * PRICE_IN + tout * PRICE_OUT) / 1e6 * j.BATCH_DISCOUNT
    print(f"실제 API 비용 (배치 가격): 입력 {tin:,} / 출력 {tout:,} 토큰 → ${cost:.2f}  (질문당 ${cost / len(qids):.3f})")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--variant", default="v0", choices=list(VARIANTS)); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("estimate"); p.add_argument("--m", type=int, default=10)
    sp.add_parser("submit"); p = sp.add_parser("collect"); p.add_argument("--wait", action="store_true"); sp.add_parser("eval")
    a = ap.parse_args(); globals()["VARIANT"] = a.variant; globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
