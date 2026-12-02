"""4단계 (2)~(5): 유형 인지 후보 생성과 소프트 부스트 (validation 에서 설정을 고른다).

입력: 기준선 TF-IDF (1단계와 같은 설정, 후보 3,930개 전체 점수) + 질문에서 뽑은 유형 (step4_types.py, step4_type_map.json)
실험 (모두 validation, 질문 유형별로 따로 본다)
  A. 후보 확대:      기준선 순위 상위 K (100/200/300) 의 정답 포함률 (R@K)
  B. 유형 풀:        언급된 유형의 상품만 모은 풀에서 TF-IDF 상위 N 을 기준선 top-100 에 더한 풀의 정답 포함률
                    (같은 크기로 기준선만 늘린 것과 비교)
  C. 소프트 부스트:  점수 = TF-IDF/(질문별 최고 TF-IDF) + β × (문서 유형의 가중치). β=0 은 기준선과 같아야 한다.
                    가중치: 신뢰도 tier (high/medium/low) 또는 전부 1 (flat), 앞 문장 언급 배율(outside) 0 / 0.25 / 0.5 / 1
                    β 는 validation NDCG@3 (전체) 으로 고른다.
  D. 적용 범위:      부스트를 모든 질문에 / 질문 유형이 '상품 비교 추천형' 인 질문에만 (질문 유형 라벨 사용)
test 는 고른 설정으로 후보만 만들고 점수는 보지 않는다 (--test 를 줘야 만든다).

실행 (저장소 루트에서):  python3 experiments/step4_candidates.py [--test]
출력: 화면 표, experiments/out/step4_results.csv, candidates_type_boost_{validation,test}.jsonl, experiment_log.csv 에 행 추가
"""
import argparse
import csv
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(ROOT / "retrieval" / "common"))
sys.path.insert(0, str(ROOT / "retrieval" / "tfidf"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluation as ev  # noqa: E402
import tfidf as tf  # noqa: E402
from step2_embeddings import update_log, write_jsonl  # noqa: E402
from step4_types import TYPES, extract, last_sentence  # noqa: E402

DATA = ROOT / "data" / "processed" / "v3"
OUT = ROOT / "experiments" / "out"
CFG = dict(ngram=[1, 3], sublinear=True, max_df=0.5, min_df=1)     # 1단계 기준선 설정
CMP = "상품 비교 추천형"
KS = [3, 10, 50, 100]
BETAS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0]
OUTSIDES = [0.0, 0.25, 0.5, 1.0]


def full_scores(split, corpus, qs, toks):
    """질문마다 corpus 3,930개 전체의 TF-IDF 코사인 (n, 3930), float32."""
    vec = tf.make_vectorizer(CFG)
    X = vec.fit_transform(toks["corpus"])
    Q = vec.transform(toks[split])
    XT = X.T.tocsr()
    return np.vstack([(Q[s:s + 500] @ XT).toarray().astype(np.float32) for s in range(0, Q.shape[0], 500)])


def type_matrix(qs, doc_type_idx, outside, use_tiers, drop_rules=()):
    """(n, 3930): 질문마다 문서의 유형에 해당하는 가중치."""
    W = np.zeros((len(qs), len(TYPES)), dtype=np.float32)
    for i, q in enumerate(qs):
        for t, w in extract(q["question"], outside=outside, use_tiers=use_tiers, drop_rules=drop_rules).items():
            W[i, TYPES.index(t)] = w
    return W, W[:, doc_type_idx]


def top_ranked(score, n=100):
    """점수 내림차순 상위 n 의 열 번호. 동점은 corpus 순서 (기준선과 같음)."""
    return np.argsort(-score, axis=1, kind="stable")[:, :n]


def evaluate(qs, order, unit_ids, groups=None):
    """order: (n, ≥100) 열 번호 → 전체 / 유형별 R@3, NDCG@3, R@10, R@50, R@100."""
    acc = defaultdict(lambda: defaultdict(list))
    for q, row in zip(qs, order):
        top = [unit_ids[j] for j in row[:100]]
        gold = set(q["reference_unit_ids"])
        for g in ("전체", q["query_type"]):
            for k in KS:
                acc[g][f"R@{k}"].append(ev.recall_at_k(top, gold, k))
            acc[g]["NDCG@3"].append(ev.ndcg_at_k(top, gold, 3))
    return {g: {"n": len(d["R@3"]), **{k: float(np.mean(v)) for k, v in d.items()}} for g, d in acc.items()}


def pool_recall(qs, pools, unit_ids):
    """pools: 질문마다 열 번호 집합 → 정답 포함률 (유형별), 평균 풀 크기."""
    acc = defaultdict(list)
    size = defaultdict(list)
    for q, pool in zip(qs, pools):
        ids = {unit_ids[j] for j in pool}
        gold = set(q["reference_unit_ids"])
        for g in ("전체", q["query_type"]):
            acc[g].append(len(gold & ids) / len(gold))
            size[g].append(len(ids))
    return {g: (float(np.mean(acc[g])), float(np.mean(size[g]))) for g in acc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="고른 설정으로 test 후보도 만든다 (점수는 안 본다)")
    a = ap.parse_args()

    corpus = tf.read_jsonl(DATA / "corpus.jsonl")
    val = tf.read_jsonl(DATA / "validation.jsonl")
    test = tf.read_jsonl(DATA / "test.jsonl")
    unit_ids = [d["unit_id"] for d in corpus]
    doc_type_idx = np.array([TYPES.index(d["product_type"]) for d in corpus])
    toks = tf.get_tokens(corpus, val, test)
    S = full_scores(("validation"), corpus, val, toks)
    is_cmp = np.array([q["query_type"] == CMP for q in val])
    rows_out = []                                   # step4_results.csv

    def add(section, name, res):
        for g, r in res.items():
            rows_out.append(dict(section=section, config=name, group=g, **{k: r[k] for k in ("n", *KS_COLS) if k in r}))
    KS_COLS = ["R@3", "NDCG@3", "R@10", "R@50", "R@100"]

    # ── 기준선 확인 ──
    order0 = top_ranked(S, 300)
    base = evaluate(val, order0, unit_ids)
    print(f"기준선 (TF-IDF N-gram) validation: R@3 {base['전체']['R@3']:.4f}, NDCG@3 {base['전체']['NDCG@3']:.4f}, R@100 {base['전체']['R@100']:.4f}"
          "  (1단계 기준선과 같아야 한다)")
    add("baseline", "baseline", base)

    # ── A. 후보 확대 ──
    print("\n== A. 기준선 후보 확대: 정답이 상위 K 안에 들어오는 비율 (R@K) ==")
    groups = ["전체"] + sorted(g for g in base if g != "전체")
    print(f"{'K':>5} " + " ".join(f"{g:>16}" for g in groups))
    for K in (100, 200, 300):
        pr = pool_recall(val, [set(r[:K]) for r in order0], unit_ids)
        print(f"{K:>5} " + " ".join(f"{pr[g][0]:>16.3f}" for g in groups))
        for g in groups:
            rows_out.append(dict(section="A_widen", config=f"top{K}", group=g, n=base[g]["n"], **{"R@100": pr[g][0]}))

    # ── B. 유형 풀 ──
    W_pool, M_pool = type_matrix(val, doc_type_idx, outside=0.5, use_tiers=True)
    print("\n== B. 유형 풀: 기준선 top-100 + (언급된 유형 상품 중 TF-IDF 상위 N). 풀 안 정답 포함률 (괄호는 풀 크기) ==")
    print(f"{'N':>5} " + " ".join(f"{g:>22}" for g in groups))
    masked = np.where(M_pool > 0, S, -1.0)              # 언급된 유형이 아닌 문서는 제외
    has_type = (M_pool > 0).any(axis=1)
    masked[~has_type] = S[~has_type]                    # 유형이 하나도 안 잡히면 전체에서 고름
    typed_order = top_ranked(masked, 300)
    for N in (50, 100, 200):
        pools = [set(order0[i, :100]) | set(typed_order[i, :N]) for i in range(len(val))]
        pr = pool_recall(val, pools, unit_ids)
        # 같은 크기로 기준선만 늘린 것과 비교
        same = [set(order0[i, :int(round(len(pools[i])))]) for i in range(len(val))]
        pr2 = pool_recall(val, same, unit_ids)
        print(f"{N:>5} " + " ".join(f"{pr[g][0]:>7.3f} ({pr[g][1]:>4.0f}) vs {pr2[g][0]:.3f}" for g in groups))
        for g in groups:
            rows_out.append(dict(section="B_typed_pool", config=f"+top{N} in types", group=g, n=base[g]["n"], **{"R@100": pr[g][0]}))
    print("  (vs 뒤 숫자 = 같은 크기로 기준선 순위만 늘렸을 때)")

    # ── C/D. 소프트 부스트 ──
    smax = S.max(axis=1, keepdims=True)
    Sn = S / np.where(smax > 0, smax, 1.0)
    best = None
    grid = []
    print("\n== C/D. 소프트 부스트 (점수 = TF-IDF/최고 + β × 유형 가중치), validation NDCG@3 로 선택 ==")
    for use_tiers, outside, scope in itertools.product([True, False], OUTSIDES, ["all", "cmp"]):
        _, M = type_matrix(val, doc_type_idx, outside, use_tiers)
        if scope == "cmp":
            M = M * is_cmp[:, None]
        for beta in BETAS:
            res = evaluate(val, top_ranked(Sn + beta * M, 100), unit_ids)
            name = f"{'tier' if use_tiers else 'flat'}|outside={outside}|scope={scope}|beta={beta}"
            grid.append((res["전체"]["NDCG@3"], name, res, (use_tiers, outside, scope, beta)))
            add("C_boost", name, res)
    # β=0 검증
    b0 = [g for g in grid if g[3][3] == 0.0][0]
    ok = abs(b0[2]["전체"]["R@3"] - base["전체"]["R@3"]) < 1e-9
    print(f"β=0 검증: R@3 {b0[2]['전체']['R@3']:.4f} → 기준선과 {'정확히 일치' if ok else '[불일치!] 확인 필요'}")

    grid.sort(key=lambda x: -x[0])
    top_row = grid[0]
    print("\n상위 5개 설정 (전체 NDCG@3 기준):")
    for nd, name, res, _ in grid[:5]:
        print(f"  NDCG@3 {nd:.4f}  R@3 {res['전체']['R@3']:.4f}  " + "  ".join(f"{g[:5]} {res[g]['R@3']:.3f}" for g in groups[1:]) + f"   {name}")
    # 범위·가중치 방식별 최고
    print("\n범위/가중치/outside 별 최고 β (전체 NDCG@3 | 상품 비교 추천형 R@3):")
    seen = {}
    for nd, name, res, (ut, out, sc, be) in grid:
        key = (ut, out, sc)
        if key not in seen:
            seen[key] = (nd, name, res)
    for (ut, out, sc), (nd, name, res) in sorted(seen.items(), key=lambda kv: -kv[1][0])[:12]:
        print(f"  {name:<46} NDCG@3 {nd:.4f}  R@3 {res['전체']['R@3']:.4f}  비교형 R@3 {res[CMP]['R@3']:.4f} NDCG@3 {res[CMP]['NDCG@3']:.4f} R@100 {res[CMP]['R@100']:.3f}")

    nd, name, res, (ut, out, sc, be) = top_row
    print(f"\n선택 (validation 전체 NDCG@3 최고): {name}")
    print("기준선 → 선택 설정")
    for g in groups:
        print(f"  {g:<16} R@3 {base[g]['R@3']:.4f} → {res[g]['R@3']:.4f} ({res[g]['R@3'] - base[g]['R@3']:+.4f}),  NDCG@3 {base[g]['NDCG@3']:.4f} → {res[g]['NDCG@3']:.4f},"
              f"  R@100 {base[g]['R@100']:.3f} → {res[g]['R@100']:.3f}")

    # 혼합 규칙 ablation (선택 설정에서 규칙 하나를 뺐을 때)
    print("\n규칙 ablation (선택 설정에서 규칙 하나 제거, 전체 NDCG@3 / 비교형 NDCG@3):")
    from step4_types import TYPE_MAP
    for rule in [r["name"] for r in TYPE_MAP["rules"]]:
        _, M = type_matrix(val, doc_type_idx, out, ut, drop_rules=(rule,))
        if sc == "cmp":
            M = M * is_cmp[:, None]
        r2 = evaluate(val, top_ranked(Sn + be * M, 100), unit_ids)
        print(f"  - {rule:<14} {r2['전체']['NDCG@3']:.4f} ({r2['전체']['NDCG@3'] - nd:+.4f}) / {r2[CMP]['NDCG@3']:.4f} ({r2[CMP]['NDCG@3'] - res[CMP]['NDCG@3']:+.4f})")

    # ── 저장 ──
    with open(OUT / "step4_results.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["section", "config", "group", "n"] + KS_COLS)
        w.writeheader()
        w.writerows(rows_out)

    def make_candidates(split, qs, Sfull):
        smx = Sfull.max(axis=1, keepdims=True)
        Sn2 = Sfull / np.where(smx > 0, smx, 1.0)
        _, M2 = type_matrix(qs, doc_type_idx, out, ut)
        if sc == "cmp":
            M2 = M2 * np.array([q["query_type"] == CMP for q in qs])[:, None]
        score = Sn2 + be * M2
        order = top_ranked(score, 100)
        rows = [dict(question_id=q["question_id"], unit_ids=[unit_ids[j] for j in o],
                     scores=[round(float(score[i, j]), 6) for j in o]) for i, (q, o) in enumerate(zip(qs, order))]
        write_jsonl(OUT / f"candidates_type_boost_{split}.jsonl", rows)
        write_jsonl(OUT / f"top3_type_boost_{split}.jsonl",
                    [dict(question_id=r["question_id"], retrieved_unit_ids=r["unit_ids"][:3]) for r in rows])

    make_candidates("validation", val, S)
    if a.test:
        make_candidates("test", test, full_scores("test", corpus, test, toks))
        print("\ntest 후보 저장 (고른 설정 적용, 점수는 보지 않음)")

    update_log("type-boost", f"TF-IDF/최고 + β×유형 가중치: {name}", res, f"β=0 기준선 일치, 규칙 {TYPE_MAP['version']}",
               changed="질문 유형 소프트 부스트 (4단계)")
    print("\nexperiment_log.csv 에 'type-boost' 한 줄 기록, 전체 결과는 step4_results.csv")


if __name__ == "__main__":
    main()
