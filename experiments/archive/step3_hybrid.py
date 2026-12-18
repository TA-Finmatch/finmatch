"""3단계: 하이브리드 재순위화 (TF-IDF 후보 100개를 임베딩 점수와 섞어서 다시 정렬).

방법
  후보  : 1단계 기준선 후보 experiments/out/candidates_baseline_<split>.jsonl (질문마다 top-100 unit_id + TF-IDF 점수)
  임베딩: experiments/out/embeddings/<모델>/{corpus,validation,test}.npy (2단계가 저장, 정규화돼 있어 내적 = 코사인)
  1. 후보 100개 각각에 질문-상품 코사인 유사도를 계산한다.
  2. 질문마다 TF-IDF 점수와 임베딩 점수를 (후보 100개 안에서) 각각 min-max 정규화한다.
  3. 선형 결합: 점수 = α × TF-IDF + (1 − α) × 임베딩, α = 0.0 ~ 1.0 (0.1 간격). α=1.0 은 기준선과 같아야 한다 (검증).
  4. RRF (Reciprocal Rank Fusion, k=60): 1/(60+TF-IDF 순위) + 1/(60+임베딩 순위) (두 순위 모두 후보 100개 안에서).
  5. 점수로 후보를 다시 정렬해서 top-3 를 평가한다.
  α 는 validation NDCG@3 으로만 고른다. test 는 고른 α 로 후보만 만들고 점수는 보지 않는다 (최종 비교 때 한 번).

실행 (저장소 루트에서):
    python3 experiments/archive/step3_hybrid.py ko-sroberta
    python3 experiments/archive/step3_hybrid.py bge-m3        # 모델 이름만 바꾸면 된다 (embeddings/<이름>/ 이 있어야 함)
옵션: --k 60 (RRF 상수)  --splits validation test  --step 0.1 (α 간격)

출력
  화면: α 별 점수 곡선, RRF 한 줄, 유형별 변화, 후보 안 정답 상한 (재순위화로 얻을 수 있는 R@3 최대치)
  experiments/out/alpha_curve_<모델>.csv
  experiments/out/candidates_hybrid_<모델>_<split>.jsonl  (최적 α)   candidates_rrf_<모델>_<split>.jsonl
  experiments/out/top3_hybrid_<모델>_<split>.jsonl 등, experiment_log.csv 에 두 줄 (선형 결합 최적 α, RRF)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 최종 파이프라인 (experiments/)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluation as ev  # noqa: E402
from step2_embeddings import evaluate_split, read_jsonl, update_log, write_jsonl  # noqa: E402

DATA = ROOT / "data" / "processed" / "v3"
OUT = ROOT / "experiments" / "out"
BASE = "baseline"


def minmax(x):
    """행마다 (후보 100개 안에서) 0~1 로 맞춘다. 전부 같으면 0."""
    lo, hi = x.min(axis=1, keepdims=True), x.max(axis=1, keepdims=True)
    span = np.where(hi - lo > 1e-12, hi - lo, 1.0)
    return (x - lo) / span


def load_split(model, split, qs, unit_pos):
    """후보 id, TF-IDF 점수, 후보에 대한 임베딩 점수 (모두 (질문 수, 100))."""
    cand = {r["question_id"]: r for r in read_jsonl(OUT / f"candidates_{BASE}_{split}.jsonl")}
    ids = [cand[q["question_id"]]["unit_ids"] for q in qs]
    tf = np.array([cand[q["question_id"]]["scores"] for q in qs], dtype=np.float64)
    D = np.load(OUT / "embeddings" / model / "corpus.npy")
    Q = np.load(OUT / "embeddings" / model / f"{split}.npy")
    if len(Q) != len(qs):
        sys.exit(f"{split} 질문 {len(qs)}개인데 임베딩은 {len(Q)}개다. --limit 으로 만든 파일이면 지우고 다시 계산하라.")
    idx = np.array([[unit_pos[u] for u in row] for row in ids])           # (n, 100) 후보의 corpus 행 번호
    emb = np.empty(idx.shape, dtype=np.float64)
    for s in range(0, len(Q), 500):                                       # 메모리를 아끼려고 500개씩
        emb[s:s + 500] = np.einsum("nd,ncd->nc", Q[s:s + 500], D[idx[s:s + 500]])
    return ids, tf, emb


def rerank(ids, score):
    """점수 높은 순으로 후보를 다시 줄 세운다. 동점은 원래(TF-IDF) 순서 유지."""
    order = np.argsort(-score, axis=1, kind="stable")
    new_ids = [[row[j] for j in o] for row, o in zip(ids, order)]
    new_scores = [[round(float(score[i, j]), 6) for j in o] for i, o in enumerate(order)]
    return new_ids, new_scores


def rrf_score(tf, emb, k):
    """후보 안 순위 (1위부터) 로 RRF. 순위는 점수 내림차순, 동점은 앞 순서."""
    def ranks(x):
        order = np.argsort(-x, axis=1, kind="stable")
        r = np.empty_like(order)
        np.put_along_axis(r, order, np.arange(1, x.shape[1] + 1)[None, :].repeat(x.shape[0], 0), axis=1)
        return r
    return 1.0 / (k + ranks(tf)) + 1.0 / (k + ranks(emb))


def save(prefix, model, split, qs, ids, scores):
    qids = [q["question_id"] for q in qs]
    write_jsonl(OUT / f"candidates_{prefix}_{model}_{split}.jsonl",
                [dict(question_id=a, unit_ids=b, scores=c) for a, b, c in zip(qids, ids, scores)])
    write_jsonl(OUT / f"top3_{prefix}_{model}_{split}.jsonl",
                [dict(question_id=a, retrieved_unit_ids=b[:3]) for a, b in zip(qids, ids)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="embeddings/<이름>/ 의 이름 (예: ko-sroberta, bge-m3, kure-v1, kure-v2)")
    ap.add_argument("--k", type=int, default=60, help="RRF 상수")
    ap.add_argument("--step", type=float, default=0.1, help="α 간격")
    ap.add_argument("--splits", nargs="+", default=["validation", "test"], choices=["validation", "test"])
    a = ap.parse_args()
    model = a.model
    if not (OUT / "embeddings" / model / "corpus.npy").exists():
        sys.exit(f"embeddings/{model}/corpus.npy 가 없다. 먼저 step2_embeddings.py {model} 을 돌려라.")

    corpus = read_jsonl(DATA / "corpus.jsonl")
    unit_pos = {d["unit_id"]: i for i, d in enumerate(corpus)}
    all_ids = {d["unit_id"] for d in corpus}
    alphas = [round(i * a.step, 4) for i in range(int(round(1 / a.step)) + 1)]

    # ── validation: α 탐색 ──
    qs = read_jsonl(DATA / "validation.jsonl")
    ids, tf, emb = load_split(model, "validation", qs, unit_pos)
    tfn, embn = minmax(tf), minmax(emb)

    # 후보 안에 있는 정답으로 본 상한 (완벽히 재순위화했을 때 Recall@3)
    ceil = {}
    for q, row in zip(qs, ids):
        gold = set(q["reference_unit_ids"])
        v = min(len(gold & set(row)), 3) / len(gold)
        for g in ("전체", q["query_type"]):
            ceil.setdefault(g, []).append(v)
    ceil = {g: sum(v) / len(v) for g, v in ceil.items()}

    results = {}
    for al in alphas:
        score = al * tfn + (1 - al) * embn
        new_ids, _ = rerank(ids, score)
        results[al] = evaluate_split(qs, new_ids)
    rrf_ids, _ = rerank(ids, rrf_score(tf, emb, a.k))
    rrf_res = evaluate_split(qs, rrf_ids)

    types = sorted(t for t in results[alphas[0]] if t != "전체")
    base = results[1.0]
    print(f"\n== {model}: 하이브리드 validation ({len(qs)}질문) ==")
    print(f"α=1.0 (TF-IDF 만): R@3 {base['전체']['R@3']:.4f}, NDCG@3 {base['전체']['NDCG@3']:.4f}  ← 1단계 기준선 0.1460 / 0.1436 과 같아야 한다")
    ref = ev.evaluate(qs, {q["question_id"]: r[:3] for q, r in zip(qs, ids)}, k=3)
    if abs(ref["mean_recall"] - base["전체"]["R@3"]) > 1e-9:
        print("[경고] α=1.0 이 기준선과 다르다. 후보 파일과 정렬 방식을 확인하라.")
    else:
        print("[확인] α=1.0 이 기준선 후보의 top-3 와 정확히 일치")
    emb_only = results[0.0]
    print(f"α=0.0 (임베딩만, 후보 100개 안): R@3 {emb_only['전체']['R@3']:.4f}, NDCG@3 {emb_only['전체']['NDCG@3']:.4f}")

    header = f"{'α':>5} {'R@3':>7} {'NDCG@3':>8} {'Δ NDCG':>8} | " + " | ".join(f"{t[:6]} R@3/NDCG@3" for t in types)
    print("\nα 별 점수 곡선 (Δ NDCG = 기준선 대비)")
    print(header)
    best_a = max(alphas, key=lambda x: (results[x]["전체"]["NDCG@3"], -x))   # validation NDCG@3 최고 (동률이면 작은 α)
    for al in alphas:
        r = results[al]
        bar = "#" * int(round(r["전체"]["NDCG@3"] * 100))
        mark = " ← 최고" if al == best_a else ""
        print(f"{al:>5.1f} {r['전체']['R@3']:>7.4f} {r['전체']['NDCG@3']:>8.4f} {r['전체']['NDCG@3'] - base['전체']['NDCG@3']:>+8.4f} | "
              + " | ".join(f"{r[t]['R@3']:.4f}/{r[t]['NDCG@3']:.4f}" for t in types) + f"  {bar}{mark}")
    rr = rrf_res
    print(f" RRF(k={a.k}) {rr['전체']['R@3']:>7.4f} {rr['전체']['NDCG@3']:>8.4f} {rr['전체']['NDCG@3'] - base['전체']['NDCG@3']:>+8.4f} | "
          + " | ".join(f"{rr[t]['R@3']:.4f}/{rr[t]['NDCG@3']:.4f}" for t in types))

    b = results[best_a]
    print(f"\n최적 α = {best_a} (validation NDCG@3 {b['전체']['NDCG@3']:.4f}, 기준선 {base['전체']['NDCG@3']:.4f})")
    print("유형별 변화 (최적 α vs 기준선) 와 후보 안 정답 상한:")
    for g in ["전체"] + types:
        print(f"  {g:<16} R@3 {base[g]['R@3']:.4f} → {b[g]['R@3']:.4f} ({b[g]['R@3'] - base[g]['R@3']:+.4f}),  "
              f"NDCG@3 {base[g]['NDCG@3']:.4f} → {b[g]['NDCG@3']:.4f},  "
              f"후보 안 정답 상한 (= R@100, 정답이 3개 이하라 완벽히 재순위하면 R@3 도 이만큼) {ceil[g]:.3f}")

    with open(OUT / f"alpha_curve_{model}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["method", "alpha", "group", "R@3", "NDCG@3", "R@10", "R@50", "R@100"])
        for al in alphas:
            for g, r in results[al].items():
                w.writerow(["linear", al, g, r["R@3"], r["NDCG@3"], r["R@10"], r["R@50"], r["R@100"]])
        for g, r in rrf_res.items():
            w.writerow([f"rrf_k{a.k}", "", g, r["R@3"], r["NDCG@3"], r["R@10"], r["R@50"], r["R@100"]])

    # ── 저장: 최적 α 로 다시 정렬한 후보 (validation, test) ──
    best_ids, best_scores = rerank(ids, best_a * tfn + (1 - best_a) * embn)
    rrf_ids, rrf_scores = rerank(ids, rrf_score(tf, emb, a.k))
    save("hybrid", model, "validation", qs, best_ids, best_scores)
    save("rrf", model, "validation", qs, rrf_ids, rrf_scores)
    if "test" in a.splits:
        tq = read_jsonl(DATA / "test.jsonl")
        if not (OUT / "embeddings" / model / "test.npy").exists():
            print("[알림] test 임베딩이 없어 test 후보는 만들지 않는다.")
        else:
            tids, ttf, temb = load_split(model, "test", tq, unit_pos)
            ids_h, sc_h = rerank(tids, best_a * minmax(ttf) + (1 - best_a) * minmax(temb))   # validation 에서 고른 α 를 그대로 적용
            ids_r, sc_r = rerank(tids, rrf_score(ttf, temb, a.k))
            save("hybrid", model, "test", tq, ids_h, sc_h)
            save("rrf", model, "test", tq, ids_r, sc_r)
            print(f"test 후보 저장 (α={best_a} 적용, 점수는 보지 않음)")

    update_log(f"hybrid-{model}", f"선형 결합 α={best_a} (validation NDCG@3 최고) + {model}, 후보 100개 재정렬",
               b, f"α=1.0 기준선과 일치, 후보 안 상한 {ceil['전체']:.3f} (= R@100)", changed="TF-IDF 후보 재순위화 (선형)")
    update_log(f"rrf-{model}", f"RRF k={a.k} + {model}, 후보 100개 재정렬", rr, "α 없음", changed="TF-IDF 후보 재순위화 (RRF)")
    print("experiment_log.csv 에 두 줄 기록 (hybrid-<모델>, rrf-<모델>)")


if __name__ == "__main__":
    main()
