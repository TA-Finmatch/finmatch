"""6단계: 문장 임베딩 점수를 5단계 최고 설정 (문서 확장 + 유형 부스트) 과 합친다.

점수 = rownorm(TF-IDF + λ × 확장 점수) + Σ δ_m × minmax(임베딩 m 의 코사인, 질문별 3,930개 전체에서) + β × 유형 가중치
  * 임베딩은 TF-IDF 후보 100개 안이 아니라 corpus 3,930개 전체에서 계산한다 (후보 밖 정답도 끌어올릴 수 있다).
  * 확장·kNN 재료는 5단계와 같다 (dev 모드는 train 5,400개, final 은 validation 6,400개 전부).
  * 임베딩 파일: experiments/out/embeddings/<모델>/{corpus,validation,test}.npy (2단계가 저장)

사용 (저장소 루트에서):
    python3 experiments/step6_embed_combine.py dev bge-m3 kure-v1   # dev 에서 비교, dev NDCG@3 로 선택
    python3 experiments/step6_embed_combine.py final                # 선택된 설정으로 test 를 한 번만 채점
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step5_expand as s5  # noqa: E402
from step2_embeddings import update_log, write_jsonl  # noqa: E402

OUT = s5.OUT
CMP = s5.CMP
BEST5 = dict(base="orig", lam=1.0, exp_src="needs", beta=1.0)       # 5단계에서 dev 로 고른 설정


def minmax_rows(S):
    lo, hi = S.min(axis=1, keepdims=True), S.max(axis=1, keepdims=True)
    return (S - lo) / np.where(hi - lo > 1e-12, hi - lo, 1.0)


def emb_cos(model, split, rows=None):
    D = np.load(OUT / "embeddings" / model / "corpus.npy")
    Q = np.load(OUT / "embeddings" / model / f"{split}.npy")
    if rows is not None:
        Q = Q[rows]
    return (Q @ D.T).astype(np.float32)


def score6(C, r, E):
    """r: 5단계 recipe (+ 'delta': {모델: δ}). E: {모델: (n,3930) 코사인}."""
    r5 = {k: v for k, v in r.items() if k not in ("delta", "beta")}
    S = s5.score(C, r5) if r5 else C.orig("base").copy()      # 유형 가중 없이 텍스트 점수만
    if r.get("emb_only"):
        S = np.zeros_like(S)
    for m, d in r.get("delta", {}).items():
        if d:
            S = S + d * minmax_rows(E[m])
    if r.get("beta", 0):
        S = S + r["beta"] * C.types(True, 0.5)
    return S


def main():
    cmd = sys.argv[1]
    D = s5.Data()
    if cmd == "dev":
        models = sys.argv[2:]
        train_idx, dev_idx = s5.load_split(D)
        dev_qs = [D.val[i] for i in dev_idx]
        C = s5.Components(D, train_idx, dev_qs, [D.t_val[i] for i in dev_idx])
        E = {m: emb_cos(m, "validation", dev_idx) for m in models}
        results = []

        def run(name, r):
            res, _, _ = s5.evaluate_scores(D, dev_qs, score6(C, r, E))
            results.append((name, r, res))
            return res

        base = run("baseline", dict(base="orig"))
        s4 = run("step4", dict(base="orig", beta=2.0))
        s5res = run("step5 best", dict(BEST5))
        print("== dev (1,000) ==")
        for n, res in (("baseline", base), ("step4", s4), ("step5", s5res)):
            print(f"  {n:<10}", s5.fmt(res, base))
        print(f"  (전체 NDCG@3 표준오차 약 ±{base['전체']['se_NDCG@3']:.3f})")

        deltas = (0.1, 0.25, 0.5, 1.0, 2.0)
        for m in models:
            run(f"{m} 단독 (3,930개 전체)", dict(emb_only=True, delta={m: 1.0}))
            for d in deltas:
                run(f"{m} + TF-IDF δ={d}", dict(base="orig", delta={m: d}))
            for beta in (0.5, 1.0, 2.0):
                for d in deltas:
                    run(f"step5(β={beta}) + {m} δ={d}", dict(BEST5, beta=beta, delta={m: d}))
        if len(models) > 1:
            m1, m2 = models[:2]
            for d1 in (0.0, 0.25, 0.5):
                for d2 in (0.25, 0.5):
                    for beta in (0.5, 1.0):
                        run(f"step5(β={beta}) + {m1} δ={d1} + {m2} δ={d2}", dict(BEST5, beta=beta, delta={m1: d1, m2: d2}))

        print("\n== 임베딩 단독 / TF-IDF 와 결합 (dev) ==")
        for n, r, res in results:
            if n.endswith("단독 (3,930개 전체)") or ("TF-IDF δ" in n and "step5" not in n):
                print(f"  {n:<44} N@3 {res['전체']['NDCG@3']:.4f} R@3 {res['전체']['R@3']:.4f} R@100 {res['전체']['R@100']:.3f} | 비교형 R@3 {res[CMP]['R@3']:.3f} R@100 {res[CMP]['R@100']:.3f}")
        print("\n== 5단계 + 임베딩, 상위 8개 (dev 전체 NDCG@3) ==")
        top = sorted(results, key=lambda x: -x[2]["전체"]["NDCG@3"])[:8]
        for n, r, res in top:
            print(f"  {n:<52} N@3 {res['전체']['NDCG@3']:.4f} R@3 {res['전체']['R@3']:.4f} R@100 {res['전체']['R@100']:.3f} | 비교형 R@3 {res[CMP]['R@3']:.3f} R@100 {res[CMP]['R@100']:.3f}")
        name, r, res = max(results, key=lambda x: x[2]["전체"]["NDCG@3"])
        print(f"\n선택 (dev 전체 NDCG@3 최고): {name}")
        print("  기준선 대비:\n  " + s5.fmt(res, base).replace(" | ", "\n  "))
        print(f"  step5 대비 전체 NDCG@3 {s5res['전체']['NDCG@3']:.4f} → {res['전체']['NDCG@3']:.4f} (차이가 표준오차 ±{res['전체']['se_NDCG@3']:.3f} 안이면 우열로 읽지 않는다)")
        print("\n== 확장이 닿는 질문 / 못 닿는 질문 ==")
        s5.subset_report(C, D, dev_qs, {"baseline": score6(C, dict(base="orig"), E),
                                        "step5": score6(C, dict(BEST5), E),
                                        "선택 설정": score6(C, r, E)})
        S6 = score6(C, r, E)
        o6 = s5.top_ranked(S6, 100)
        write_jsonl(OUT / "candidates_step6_dev.jsonl", [dict(question_id=q["question_id"], unit_ids=[D.unit_ids[j] for j in o],
                    scores=[round(float(S6[i, j]), 6) for j in o]) for i, (q, o) in enumerate(zip(dev_qs, o6))])
        (OUT / "step6_chosen.json").write_text(json.dumps(dict(name=name, recipe=r, models=models, dev=res), ensure_ascii=False, indent=2), encoding="utf-8")
        with open(OUT / "step6_dev_results.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f); w.writerow(["config", "group", "n", "R@3", "NDCG@3", "R@100"])
            for n, _, rs in results:
                for g, v in rs.items():
                    w.writerow([n, g, v["n"], v["R@3"], v["NDCG@3"], v["R@100"]])
        update_log(f"dev:step6 {name}", "TF-IDF + 확장 + 유형 + 임베딩 (dev 1,000개 분할)", res, "dev, δ·β 는 dev 로 선택", changed="6단계 임베딩 결합")
        print("\n저장: out/step6_chosen.json, step6_dev_results.csv")
    else:
        chosen = json.loads((OUT / "step6_chosen.json").read_text(encoding="utf-8"))
        name, r, models = chosen["name"], chosen["recipe"], chosen["models"]
        swap = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)       # 예: bge-m3-ft=ft-final-B (같은 δ 로 다른 임베딩을 쓴다)
        C = s5.Components(D, list(range(len(D.val))), D.test, D.t_test)
        E = {m: emb_cos(swap.get(m, m), "test") for m in models}
        print(f"test {len(D.test)}개, 확장은 validation 6,400개 전부로 fit. 선택 설정: {name}" + (f" (임베딩 교체: {swap})" if swap else ""))
        out = {}
        for lab, rr in (("baseline", dict(base="orig")), ("step4", dict(base="orig", beta=2.0)), ("step5", dict(BEST5)), ("step6", r)):
            out[lab] = s5.evaluate_scores(D, D.test, score6(C, rr, E))
        base = out["baseline"][0]
        print("\n== test (한 번만 채점) ==")
        for lab, (res, _, _) in out.items():
            print(f"  {lab:<9}", s5.fmt(res, base))
        print("\n== 확장이 닿는 질문 / 못 닿는 질문 ==")
        s5.subset_report(C, D, D.test, {lab: score6(C, rr, E) for lab, rr in
                                        (("baseline", dict(base="orig")), ("step4", dict(base="orig", beta=2.0)), ("step5", dict(BEST5)), ("step6", r))})
        S = score6(C, r, E)
        order = s5.top_ranked(S, 100)
        write_jsonl(OUT / ("candidates_step6_test.jsonl" if not swap else "candidates_step6_test_" + "_".join(swap.values()) + ".jsonl"), [dict(question_id=q["question_id"], unit_ids=[D.unit_ids[j] for j in o],
                    scores=[round(float(S[i, j]), 6) for j in o]) for i, (q, o) in enumerate(zip(D.test, order))])
        update_log(f"test:step6 {name}", "test 801개 (확장은 validation 6,400개 전부로 fit)", out["step6"][0], "test 1회", changed="6단계 최종 (test)")
        print("\n저장: candidates_step6_test.jsonl, experiment_log.csv")


if __name__ == "__main__":
    main()
