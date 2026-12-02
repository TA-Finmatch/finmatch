"""29b단계: 정제 변형 (ft-D1, ft-D4) 을 기준 (ft-C) 과 dev 에서 비교한다 (CPU, API 안 씀).

step6 `dev` 모드는 candidates_step6_dev.jsonl·step6_chosen.json·experiment_log.csv 를 덮어쓰므로, 같은 점수 식을 쓰되
아무것도 덮어쓰지 않는 읽기 전용 비교를 따로 만든다. 새 후보 파일만 out/candidates_step29_<모델>_dev.jsonl 로 쓴다.
  1) 임베딩 단독 (corpus 3,930개 전체 검색): 학습 로그의 dev 점수를 저장된 임베딩이 재현하는지도 확인
  2) step5(β) + 임베딩 δ 결합: 모델마다 같은 격자 (β 0.5/1/2 × δ 0.25~2) 에서 dev NDCG@3 최고와, ft-C 가 고른 설정을 그대로 쓴 값
  3) 질문별 짝지은 차이 (부트스트랩 95% 구간) — 표준오차 0.01 보다 작은 차이를 우열로 읽지 않기 위해
사용:  python experiments/step29b_compare.py ft-C ft-D1 ft-D4
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step5_expand as s5  # noqa: E402
import step6_embed_combine as s6  # noqa: E402
from step2_embeddings import write_jsonl  # noqa: E402

OUT = s5.OUT
DELTAS = (0.25, 0.5, 1.0, 2.0)
BETAS = (0.5, 1.0, 2.0)


def per_q_ndcg(D, qs, S):
    """질문별 NDCG@3 (step5.evaluate_scores 의 내부 정의와 같은 평가 함수 사용)."""
    import evaluation as ev
    order = s5.top_ranked(S, 100)
    out = []
    for q, o in zip(qs, order):
        top = [D.unit_ids[j] for j in o]
        out.append(ev.ndcg_at_k(top, set(q["reference_unit_ids"]), 3))
    return np.array(out)


def main():
    models = sys.argv[1:] or ["ft-C", "ft-D1", "ft-D4"]
    D = s5.Data()
    train_idx, dev_idx = s5.load_split(D)
    dev_qs = [D.val[i] for i in dev_idx]
    C = s5.Components(D, train_idx, dev_qs, [D.t_val[i] for i in dev_idx])
    E = {m: s6.emb_cos(m, "validation", dev_idx) for m in models}
    best, rows, pq = {}, {}, {}
    for m in models:
        res_only, _, _ = s5.evaluate_scores(D, dev_qs, s6.score6(C, dict(emb_only=True, delta={m: 1.0}), E))
        rows[m] = dict(only=res_only["전체"])
        grid = []
        for beta in BETAS:
            for d in DELTAS:
                r = dict(s6.BEST5, beta=beta, delta={m: d})
                res, _, _ = s5.evaluate_scores(D, dev_qs, s6.score6(C, r, E))
                grid.append((res["전체"]["NDCG@3"], beta, d, res["전체"]))
        grid.sort(key=lambda x: -x[0])
        best[m] = grid[0]
        rows[m]["grid"] = {(b, d): g for _, b, d, g in grid}
    ref = models[0]
    rb, rd = best[ref][1], best[ref][2]
    print(f"== dev 1,000 (표준오차 약 0.01).  기준 {ref} 의 최적 설정: β={rb}, δ={rd} ==")
    print(f"{'모델':<8} {'임베딩 단독 NDCG@3':>18} {'R@100':>7} | {'최고 설정 (β,δ)':>16} {'NDCG@3':>7} {'R@3':>6} | {ref+'의 설정 그대로':>16} {'NDCG@3':>7} {'R@3':>6}")
    for m in models:
        o = rows[m]["only"]; _, b, d, g = best[m]; same = rows[m]["grid"][(rb, rd)]
        print(f"{m:<8} {o['NDCG@3']:>18.4f} {o['R@100']:>7.3f} | {str((b, d)):>16} {g['NDCG@3']:>7.4f} {g['R@3']:>6.3f} | {'':>16} {same['NDCG@3']:>7.4f} {same['R@3']:>6.3f}")
    # 짝지은 차이 (ref 의 설정을 공통으로)
    pq = {}
    for m in models:
        S = s6.score6(C, dict(s6.BEST5, beta=rb, delta={m: rd}), E)
        pq[m] = per_q_ndcg(D, dev_qs, S)
        o = s5.top_ranked(S, 100)
        write_jsonl(OUT / f"candidates_step29_{m}_dev.jsonl", [dict(question_id=q["question_id"], unit_ids=[D.unit_ids[j] for j in oo]) for q, oo in zip(dev_qs, o)])
    rng = np.random.default_rng(0)
    print(f"\n== 질문별 짝지은 차이 (같은 설정 β={rb}, δ={rd}, NDCG@3, 부트스트랩 95% 구간) ==")
    for m in models[1:]:
        diff = pq[m] - pq[ref]
        bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"  {m} − {ref}: {diff.mean():+.4f}  [{lo:+.4f}, {hi:+.4f}]  {'(0 을 포함: 우열 없음)' if lo <= 0 <= hi else '(0 을 포함하지 않음)'}")
    print("\n후보 파일: " + ", ".join(f"candidates_step29_{m}_dev.jsonl" for m in models))


if __name__ == "__main__":
    main()
