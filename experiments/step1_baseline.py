"""1단계: 기준선 정리.

하는 일
  1. 두 줄 기준표를 만든다: 'proposal' (제안서 베이스라인, TF-IDF 1-gram) 과 'baseline' (실험 기준선, TF-IDF + N-gram).
  2. 두 모델 모두 질문마다 상위 TOP_N(100)개 후보를 '순위 + TF-IDF 점수'와 함께 저장한다 (validation, test).
     * test 는 설정을 고정한 채 후보만 만든다. 설정을 test 로 고르지 않는다.
  3. 점수표: 전체와 질문 유형 3개별 Recall@3 · NDCG@3 · Recall@100 (validation, 노션 실험표에 붙일 한 줄 CSV 포함).
  4. 실행 환경(라이브러리 버전, 토큰화 지문)을 기록한다.
  5. 진단 때 값(기대값)과 맞는지 확인해서 어긋나면 경고한다.

실행 (저장소 루트에서):  python3 experiments/step1_baseline.py
출력: experiments/out/ 아래
  candidates_<model>_<split>.jsonl : {"question_id", "unit_ids": [...100], "scores": [...100]}  (1위부터)
  top3_<model>_<split>.jsonl       : evaluation/evaluation.py 로 바로 채점할 수 있는 형식
  metrics.json · experiment_log.csv · environment.txt
"""
import csv
import json
import platform
import sys
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(ROOT / "retrieval" / "common"))
sys.path.insert(0, str(ROOT / "retrieval" / "tfidf"))
import evaluation as ev      # noqa: E402
import kiwi_tokenizer as kt  # noqa: E402
import tfidf as tf           # noqa: E402

DATA = ROOT / "data" / "processed" / "v3"
OUT = ROOT / "experiments" / "out"
OUT.mkdir(parents=True, exist_ok=True)

TOP_N = 100          # ★ 후보 개수
KS = [3, 10, 50, 100]

# ★ 두 줄 기준표. 설정은 results/tfidf/best_configs.json (validation NDCG@3 로 고른 값) 과 같다.
MODELS = {
    "proposal": dict(label="제안서 베이스라인 (TF-IDF 1-gram)",
                     cfg=dict(ngram=[1, 1], sublinear=False, max_df=0.5, min_df=2),
                     expect=dict(recall3=0.1042, ndcg3=0.1025)),
    "baseline": dict(label="실험 기준선 (TF-IDF + N-gram 1-3)",
                     cfg=dict(ngram=[1, 3], sublinear=True, max_df=0.5, min_df=1),
                     expect=dict(recall3=0.1460, ndcg3=0.1436)),
}


def rank_with_scores(vec, doc_texts, query_texts, unit_ids, n=TOP_N, chunk=500):
    """tfidf.rank_top_k 와 같은 방식 (corpus 에만 fit, 코사인, 동점은 corpus 순서). 점수도 같이 돌려준다."""
    X = vec.fit_transform(doc_texts)
    Q = vec.transform(query_texts)
    XT = X.T.tocsr()
    ids, scores = [], []
    for s in range(0, Q.shape[0], chunk):
        S = (Q[s:s + chunk] @ XT).toarray()
        order = np.argsort(-S, axis=1, kind="stable")[:, :n]
        ids.extend([[unit_ids[j] for j in row] for row in order])
        scores.extend([[round(float(S[i, j]), 6) for j in row] for i, row in enumerate(order)])
    return ids, scores


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    corpus, val, test = tf.load_all()
    toks = tf.get_tokens(corpus, val, test)          # 공통 Kiwi 토큰화 (캐시: scratch/cache/tokens)
    unit_ids = [d["unit_id"] for d in corpus]
    corpus_ids = set(unit_ids)
    splits = {"validation": val, "test": test}

    # 환경 기록
    env = [f"python {platform.python_version()}"]
    env += [f"{p} {version(p)}" for p in ("numpy", "scipy", "scikit-learn", "kiwipiepy", "kiwipiepy_model")]
    env.append(f"tokenizer retrieval/common/kiwi_tokenizer.py config_id={kt.config_id()}")
    (OUT / "environment.txt").write_text("\n".join(env) + "\n", encoding="utf-8")

    metrics, log_rows = {}, []
    for name, m in MODELS.items():
        for split, qs in splits.items():
            ids, scores = rank_with_scores(tf.make_vectorizer(m["cfg"]), toks["corpus"], toks[split], unit_ids)
            qids = [q["question_id"] for q in qs]
            write_jsonl(OUT / f"candidates_{name}_{split}.jsonl",
                        [dict(question_id=a, unit_ids=b, scores=c) for a, b, c in zip(qids, ids, scores)])
            write_jsonl(OUT / f"top3_{name}_{split}.jsonl",
                        [dict(question_id=a, retrieved_unit_ids=b[:3]) for a, b in zip(qids, ids)])
            if split != "validation":
                continue                                  # 점수는 validation 만 본다 (test 는 최종 비교 때 한 번)

            # 질문마다 K 별 Recall, NDCG@3 → 전체 · 유형별 평균
            acc = defaultdict(lambda: defaultdict(list))
            for q, top in zip(qs, ids):
                gold = set(q["reference_unit_ids"])
                for grp in ("전체", q["query_type"]):
                    for k in KS:
                        acc[grp][f"R@{k}"].append(ev.recall_at_k(top, gold, k))
                    acc[grp]["NDCG@3"].append(ev.ndcg_at_k(top, gold, 3))
            res = {g: {"n": len(d["R@3"]), **{k: sum(v) / len(v) for k, v in d.items()}} for g, d in acc.items()}
            metrics[name] = dict(label=m["label"], config=m["cfg"], validation=res)

            # 기대값 (진단 때 값) 과 비교
            got = res["전체"]
            for key, got_v in (("recall3", got["R@3"]), ("ndcg3", got["NDCG@3"])):
                if abs(got_v - m["expect"][key]) > 0.003:
                    print(f"[경고] {name} {key}={got_v:.4f} 가 기대값 {m['expect'][key]} 와 다르다 (라이브러리 버전 차이 이상)")

            # 공통 평가 코드로 한 번 더 검산
            chk = ev.evaluate(qs, {q["question_id"]: top[:3] for q, top in zip(qs, ids)}, k=3, corpus_ids=corpus_ids)
            assert abs(chk["mean_recall"] - got["R@3"]) < 1e-9, "evaluation.py 와 Recall@3 이 다르다"

    # 화면 출력
    print("\n== validation (유형별은 R@3 / NDCG@3 / R@100) ==")
    for name, m in metrics.items():
        print(f"\n[{name}] {m['label']}")
        for g, r in sorted(m["validation"].items(), key=lambda kv: (kv[0] != "전체", kv[0])):
            print(f"  {g:<16} n={r['n']:<5} R@3 {r['R@3']:.4f}  NDCG@3 {r['NDCG@3']:.4f}  R@10 {r['R@10']:.4f}  R@50 {r['R@50']:.4f}  R@100 {r['R@100']:.4f}")

    (OUT / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    # 노션 실험표용 한 줄 (열: 실험 이름, 바꾼 것, 설정, val R@3, val NDCG@3, val R@100, 유형별 R@3, 메모)
    types = [t for t in sorted(next(iter(metrics.values()))["validation"]) if t != "전체"]
    with open(OUT / "experiment_log.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["실험 이름", "바꾼 것", "설정", "val R@3", "val NDCG@3", "val R@100"]
                   + [f"R@3 {t}" for t in types] + ["유형별 R@100"] + ["메모"])
        for name, m in metrics.items():
            v = m["validation"]
            w.writerow([name, "-", tf.describe(m["config"]), f"{v['전체']['R@3']:.4f}", f"{v['전체']['NDCG@3']:.4f}",
                        f"{v['전체']['R@100']:.4f}"] + [f"{v[t]['R@3']:.4f}" for t in types]
                       + [" / ".join(f"{t} {v[t]['R@100']:.3f}" for t in types)] + [m["label"]])
    print(f"\n저장: {OUT}")


if __name__ == "__main__":
    main()
