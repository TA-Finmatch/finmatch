"""RAG 평가: 검색 지표 + 생성 답변 자동 점검 + LLM 판정.

질문 묶음 (--set)
  check : 학습 질문 6,400개 중 무작위 50개 (시드 0). 지시문이 잘 작동하는지 점검용.
          임베딩 모델과 LambdaMART 가 이 질문으로 학습했으므로 검색 점수가 실제보다 좋다. 성능 숫자로 쓰지 않는다.
  final : 평가 질문 801개 중 무작위로 고정한 100개 (시드 0, rag/eval_final_ids.txt). 지시문을 확정한 뒤 한 번만 돌린다.
          한 번 돌리면 rag/outputs/eval_final.done 을 남기고, 다시 돌리려면 --force 가 필요하다.
나머지 평가 질문은 쓰지 않는다.

지표
  검색      Recall@3, NDCG@3 (데이터셋 정답 기준)
  자동 점검  없는 상품 ID 를 만든 답변 비율, 근거 인용이 상품 글에 실제로 있는 비율, '맞는 상품 없음' 비율,
            추천한 상품 중 데이터셋 정답에 있는 비율
  LLM 판정  근거 충실도 (이유가 상품 정보로 뒷받침되는가, 1~5), 질문 적합성 (고객 조건에 맞는 추천인가, 1~5)

사용 (저장소 루트에서):
  python rag/evaluate.py --set check --estimate          # 예상 비용만 (API 과금 없음)
  python rag/evaluate.py --set check                     # 생성 + 판정 (과금)
  python rag/evaluate.py --set final --estimate
  python rag/evaluate.py --set final
  옵션: --n 50 (check 묶음 크기), --judge-model claude-opus-5-5, --no-judge
생성·판정 결과는 rag/outputs/eval_<set>_*.jsonl 에 질문마다 쌓여서, 중간에 멈춰도 이어서 돌린다.
"""
import argparse
import json
import random
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*encountered in matmul")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")

import numpy as np  # noqa: E402

import generate as gen  # noqa: E402
from pipeline import Pipeline, EST_OUTPUT_TOKENS, slim  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
import evaluation as ev  # noqa: E402

RAG = Path(__file__).resolve().parent
OUT = RAG / "outputs"
FINAL_IDS = RAG / "eval_final_ids.txt"
JUDGE_VERSION = "v2"

JUDGE_SYSTEM = """당신은 금융 상품 추천 답변을 채점하는 평가자입니다.
<question> 은 고객 질문, <products> 는 추천 시스템이 받은 후보 상품 정보 (이것이 유일한 근거 자료), <answer> 는 채점할 답변 (JSON) 입니다.

두 항목을 1~5 정수로 채점합니다.
- faithfulness (근거 충실도): 답변의 추천 이유와 근거가 <products> 에 적힌 내용으로 뒷받침되는가.
  5 = 모든 주장이 상품 정보와 일치. 3 = 일부 주장이 상품 정보에 없거나 과장됨. 1 = 상품 정보와 어긋나거나 지어낸 내용이 중심.
  상품 정보에 없는 수익률·수수료·운용사 평가 등을 말하면 감점합니다.
- relevance (질문 적합성): 추천이 고객 조건 (위험 수용도, 기간, 목적, 상품 유형, 세제·만기·납입 조건 등) 에 맞는가.
  5 = 조건에 잘 맞는 상품을 고르고 맞지 않는 상품은 제외함. 3 = 일부 조건을 놓침. 1 = 조건과 반대되는 상품을 추천함.
  후보 중 맞는 상품이 정말 없을 때 '없다' 고 답했다면 높게 줍니다. 맞는 상품이 있는데 '없다' 고 했다면 낮게 줍니다.
issues 에는 감점 이유를 짧게 적고, 없으면 빈 목록으로 둡니다. 답변의 문체가 아니라 내용만 봅니다."""

JUDGE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["faithfulness", "faithfulness_issues", "relevance", "relevance_issues"],
    "properties": {
        "faithfulness": {"type": "integer"}, "faithfulness_issues": {"type": "array", "items": {"type": "string"}},
        "relevance": {"type": "integer"}, "relevance_issues": {"type": "array", "items": {"type": "string"}},
    },
}


def judge_params(question, context, answer, model):
    a = {k: v for k, v in answer.items() if k != "risk_notice"}
    msg = (f"<question>\n{question}\n</question>\n\n<products>\n{context}\n</products>\n\n"
           f"<answer>\n{json.dumps(a, ensure_ascii=False, indent=1)}\n</answer>")
    return dict(model=model, max_tokens=4000, system=JUDGE_SYSTEM,
                output_config={"effort": "medium", "format": {"type": "json_schema", "schema": JUDGE_SCHEMA}},
                messages=[{"role": "user", "content": msg}])


def judge(cl, question, context, answer, model):
    import anthropic
    try:
        r = cl.messages.create(**judge_params(question, context, answer, model))
    except anthropic.APIStatusError as e:
        return dict(score=None, error=f"{e.status_code}: {e.message}", usage=dict(input_tokens=0, output_tokens=0))
    usage = dict(input_tokens=r.usage.input_tokens, output_tokens=r.usage.output_tokens)
    raw = "".join(b.text for b in r.content if b.type == "text")
    try:
        return dict(score=json.loads(raw), error=None, usage=usage, stop_reason=r.stop_reason)
    except json.JSONDecodeError:
        return dict(score=None, error=f"판정 파싱 실패 (stop_reason={r.stop_reason})", usage=usage)


def question_ids(P, which, n):
    D = P.retriever.D
    if which == "check":
        ids = sorted(q["question_id"] for q in D.val)
        return random.Random(0).sample(ids, n)
    if not FINAL_IDS.exists():
        ids = sorted(q["question_id"] for q in D.test)
        FINAL_IDS.write_text("\n".join(sorted(random.Random(0).sample(ids, 100))) + "\n", encoding="utf-8")
    return FINAL_IDS.read_text(encoding="utf-8").split()


def load_done(path):
    if not path.exists():
        return {}
    return {r["question_id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r}


def summarize(rows, judged):
    n = len(rows)
    # 검색 지표는 그동안의 실험과 같은 기준 (LambdaMART 상위 3개 유닛, 클래스 묶기 전) 으로 잰다
    r3 = [ev.recall_at_k(r["candidates"], set(r["reference_unit_ids"]), 3) for r in rows]
    n3 = [ev.ndcg_at_k(r["candidates"], set(r["reference_unit_ids"]), 3) for r in rows]
    # 참고: 클래스 묶은 뒤 문맥에 들어간 상품 3개 (묶인 유닛 포함) 에 정답이 하나라도 있는 질문 비율
    ctx_hit = [bool(set(r["reference_unit_ids"]) & {m for t in r["top"] for m in t["members"]}) for r in rows]
    gen_ok = [r for r in rows if r.get("answer")]
    unknown = sum(bool(r["verification"]["unknown_ids"]) for r in gen_ok)
    ev_tot = sum(r["verification"]["excerpt_total"] for r in gen_ok)
    ev_found = sum(r["verification"]["excerpt_found"] for r in gen_ok)
    none = sum(not r["answer"]["recommendations"] for r in gen_ok)
    rec = [(set(x["members"]), set(r["reference_unit_ids"])) for r in gen_ok for x in r["answer"]["recommendations"]]
    se = lambda v: float(np.std(v) / np.sqrt(len(v))) if len(v) > 1 else float("nan")
    out = dict(n=n, recall3=float(np.mean(r3)), ndcg3=float(np.mean(n3)), ndcg3_se=se(n3),
               generated=len(gen_ok), failed=n - len(gen_ok),
               answers_with_unknown_id=unknown, evidence_found_rate=ev_found / ev_tot if ev_tot else float("nan"),
               no_suitable_answers=none, n_recommended=len(rec),
               recommended_in_dataset_answer=(sum(bool(p & g) for p, g in rec) / len(rec)) if rec else float("nan"),
               context_has_answer=float(np.mean(ctx_hit)))
    sc = [j["score"] for j in judged.values() if j.get("score")]
    if sc:
        f = [s["faithfulness"] for s in sc]; v = [s["relevance"] for s in sc]
        out.update(judged=len(sc), faithfulness=float(np.mean(f)), faithfulness_se=se(f),
                   relevance=float(np.mean(v)), relevance_se=se(v))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=["check", "final"], required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--judge-model", default=gen.MODEL, choices=list(gen.PRICES))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    done_flag = OUT / "eval_final.done"
    if a.set == "final" and done_flag.exists() and not a.force and not a.estimate:
        sys.exit(f"평가 질문 최종 평가는 이미 한 번 돌렸습니다 ({done_flag}). 다시 돌리려면 --force")
    P = Pipeline(k=3)
    ids = question_ids(P, a.set, a.n)
    res = P.retrieve(ids)
    if a.estimate:
        e = P.estimate(res)
        pin, pout = gen.PRICES[P.model]
        jin, jout = gen.PRICES[a.judge_model]
        n_in = sum(e["input_tokens"])
        # 판정 입력 ≈ 생성 입력 + 답변 JSON (약 800 토큰), 판정 출력 ≈ 500~2,000 토큰 (thinking 포함 추정)
        j_lo = 0 if a.no_judge else (n_in + len(res) * 800) / 1e6 * jin + len(res) * 500 / 1e6 * jout
        j_hi = 0 if a.no_judge else (n_in + len(res) * 800) / 1e6 * jin + len(res) * 2000 / 1e6 * jout
        print(f"\n[{a.set}] 질문 {len(res)}개, 생성 {P.model}, 판정 {'없음' if a.no_judge else a.judge_model}")
        print(f"  생성 입력 토큰 {n_in:,} (질문당 평균 {n_in // len(res):,})")
        print(f"  생성 예상 ${e['usd_low']:.2f} ~ ${e['usd_high']:.2f}  (출력 질문당 {EST_OUTPUT_TOKENS[0]:,}~{EST_OUTPUT_TOKENS[1]:,} 토큰 가정)")
        print(f"  판정 예상 ${j_lo:.2f} ~ ${j_hi:.2f}")
        print(f"  합계 ${e['usd_low'] + j_lo:.2f} ~ ${e['usd_high'] + j_hi:.2f}")
        return
    gpath = OUT / f"eval_{a.set}_gen_{gen.PROMPT_VERSION}.jsonl"
    jpath = OUT / f"eval_{a.set}_judge_{gen.PROMPT_VERSION}_{JUDGE_VERSION}_{a.judge_model}.jsonl"
    gdone, jdone = load_done(gpath), load_done(jpath)
    cl = P.client()
    cost = 0.0
    rows = []
    for i, r in enumerate(res, 1):
        qid = r["question_id"]
        if qid in gdone:
            g = gdone[qid]
            r.update({k: g[k] for k in ("answer", "verification", "generation", "cost_usd")})
        else:
            r.update(P.answer(r))
            cost += r["cost_usd"]
            with open(gpath, "a", encoding="utf-8") as f:
                f.write(json.dumps({k: v for k, v in slim(r).items() if k != "text"}, ensure_ascii=False) + "\n")
        if not a.no_judge and r.get("answer") and qid not in jdone:
            j = judge(cl, r["question"], r["context"], r["answer"], a.judge_model)
            j["question_id"] = qid
            cost += gen.cost(j["usage"], a.judge_model)
            jdone[qid] = j
            with open(jpath, "a", encoding="utf-8") as f:
                f.write(json.dumps(j, ensure_ascii=False) + "\n")
        rows.append(r)
        print(f"  {i}/{len(res)} {qid} 완료 (이번 실행 비용 ${cost:.3f})", flush=True)
    s = summarize(rows, {k: v for k, v in jdone.items() if k in set(ids)})
    s.update(set=a.set, model=P.model, judge_model=None if a.no_judge else a.judge_model,
             prompt_version=gen.PROMPT_VERSION, judge_version=JUDGE_VERSION, run_cost_usd=round(cost, 4))
    (OUT / f"eval_{a.set}_summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    if a.set == "final":
        done_flag.write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    print("\n== 결과 ==")
    note = " (학습 질문이라 실제보다 높게 나옴, 성능 숫자로 쓰지 않음)" if a.set == "check" else ""
    print(f"  검색: Recall@3 {s['recall3']:.3f}, NDCG@3 {s['ndcg3']:.3f} (±{s['ndcg3_se']:.3f}){note}")
    print(f"        문맥 상품 3개 (클래스 묶음 포함) 에 정답이 하나라도 있는 질문 {s['context_has_answer']:.1%}")
    print(f"  생성: 성공 {s['generated']}/{s['n']}, 없는 상품 ID 를 만든 답변 {s['answers_with_unknown_id']}개, "
          f"발췌 확인 {s['evidence_found_rate']:.1%}, '맞는 상품 없음' {s['no_suitable_answers']}개")
    print(f"        추천 {s['n_recommended']}개 중 데이터셋 정답에 있는 비율 {s['recommended_in_dataset_answer']:.1%}")
    if "faithfulness" in s:
        print(f"  판정 ({s['judged']}개): 근거 충실도 {s['faithfulness']:.2f} (±{s['faithfulness_se']:.2f}), "
              f"질문 적합성 {s['relevance']:.2f} (±{s['relevance_se']:.2f}) / 5")
    print(f"  이번 실행 비용 ${cost:.3f}. 저장: {OUT}")


if __name__ == "__main__":
    main()
