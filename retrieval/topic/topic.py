"""토픽 기반 검색: LSA · LDA · NMF (TF-IDF 베이스라인과 같은 규칙).

규칙 요약 (retrieval/tfidf/tfidf.py 와 같다)
- 검색 후보: corpus.jsonl 3,930개 전체, 상품 필터 없음.
- 입력: 질문의 `question`. `reference_unit_ids` 는 채점에서만 쓴다 (검색 함수는 읽지도 않는다).
- 토큰화: 팀 공통 모듈 retrieval/common/kiwi_tokenizer.py 를 그대로 쓴다.
  문서 (`search_text`) 와 질문 (`question`) 을 같은 함수로 자른다. 낱말 하나씩 (n-gram 1 ~ 1) 만 쓴다.
- 벡터화기와 토픽 모델은 corpus 의 `search_text` 에만 fit 하고, 질문은 transform 만 한다.
- 출력: 질문마다 서로 다른 unit_id 상위 3개. 한 줄에 {"question_id", "retrieved_unit_ids"}. 동점은 corpus 순서.
- 설정은 validation 의 NDCG@3 으로만 고른다. test 는 `final` 로 설정을 고정한 뒤 한 번만 돌린다.

세 모델
- LSA: TF-IDF 행렬 → TruncatedSVD (n 차원) → 코사인 유사도.
- NMF: TF-IDF 행렬 → NMF (n 토픽, nndsvda, frobenius) → 코사인 유사도.
- LDA: 낱말 수 (Count) 행렬 → LatentDirichletAllocation (n 토픽, batch) → 토픽 분포끼리 코사인 또는 헬링거 유사도.

사용 (저장소 루트에서)
    python retrieval/topic/topic.py grid     # validation 에서 설정 탐색 → results/topic/
    python retrieval/topic/topic.py final    # best_configs.json 의 설정으로 test 결과 JSONL 생성 (한 번만)
    python retrieval/topic/topic.py summary  # 저장된 예측 JSONL 을 채점해 평균 점수 표 (summary.csv · summary.md)
    python retrieval/topic/topic.py grid --model lda   # 한 모델만
"""

import argparse
import csv
import itertools
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.decomposition import NMF, LatentDirichletAllocation, TruncatedSVD
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(ROOT / "retrieval" / "common"))
import evaluation as ev  # noqa: E402  공통 평가 코드 (팀 공용)
import kiwi_tokenizer as kt  # noqa: E402  공통 토큰화 (팀 공용)

DATA = ROOT / "data" / "processed" / "v3"
OUT = ROOT / "results" / "topic"
CACHE_DIR = ROOT / "scratch" / "cache" / "tokens"  # scratch/ 는 .gitignore 대상
K = 3
SEED = 42
MODELS = {"LSA": "lsa", "LDA": "lda", "NMF": "nmf"}  # 모델 이름 → 파일 이름 앞부분


# ── 입출력 ──────────────────────────────────────────────────
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_all():
    return (read_jsonl(DATA / "corpus.jsonl"), read_jsonl(DATA / "validation.jsonl"),
            read_jsonl(DATA / "test.jsonl"))


def write_environment():
    import platform
    from importlib.metadata import version

    OUT.mkdir(parents=True, exist_ok=True)
    lines = [f"python {platform.python_version()}"]
    lines += [f"{p} {version(p)}" for p in ("numpy", "scipy", "scikit-learn", "kiwipiepy", "kiwipiepy_model")]
    lines.append(f"tokenizer retrieval/common/kiwi_tokenizer.py config_id={kt.config_id()}")
    (OUT / "environment.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def get_tokens(corpus, val, test):
    """문서와 질문을 공통 토크나이저로 자른다 (tfidf.py 와 같은 캐시 이름이라 캐시를 같이 쓴다)."""
    def cut(name, texts):
        return kt.tokenize_all(texts, cache_dir=CACHE_DIR, name=name)

    return {
        "corpus": cut("corpus", [d["search_text"] for d in corpus]),
        "validation": cut("validation", [q["question"] for q in val]),
        "test": cut("test", [q["question"] for q in test]),
    }


def _identity(tokens):
    return tokens


# ── 벡터화 · 모델 ───────────────────────────────────────────
def make_vectorizer(cfg):
    """LSA · NMF 는 TF-IDF, LDA 는 낱말 수. 토큰은 공통 토크나이저가 정한 그대로 쓴다."""
    if cfg["model"] == "LDA":
        return CountVectorizer(analyzer=_identity, max_df=cfg["max_df"], min_df=cfg["min_df"])
    return TfidfVectorizer(analyzer=_identity, sublinear_tf=cfg["sublinear"],
                           max_df=cfg["max_df"], min_df=cfg["min_df"])


def make_model(cfg):
    n = cfg["n_components"]
    if cfg["model"] == "LSA":
        return TruncatedSVD(n_components=n, algorithm="randomized", n_iter=7, random_state=SEED)
    if cfg["model"] == "NMF":
        return NMF(n_components=n, init="nndsvda", solver="cd", beta_loss="frobenius",
                   max_iter=400, tol=1e-4, random_state=SEED)
    return LatentDirichletAllocation(n_components=n, learning_method="batch", max_iter=cfg["max_iter"],
                                     random_state=SEED, n_jobs=1)


def describe(cfg):
    m = cfg["model"]
    parts = ["shared Kiwi tokenizer", "ngram=(1, 1)"]
    if m == "LDA":
        parts += ["Count", f"max_df={cfg['max_df']}", f"min_df={cfg['min_df']}",
                  f"topics={cfg['n_components']}", f"max_iter={cfg['max_iter']}", f"similarity={cfg['similarity']}"]
    else:
        parts += [f"TF-IDF sublinear_tf={cfg['sublinear']}", f"max_df={cfg['max_df']}", f"min_df={cfg['min_df']}",
                  f"{'dims' if m == 'LSA' else 'topics'}={cfg['n_components']}", "similarity=cosine"]
    return ", ".join(parts)


def fit_transform(cfg, doc_tokens, query_tokens):
    """corpus 에만 fit, 질문은 transform. (문서 벡터, 질문 벡터, 진단 정보) 를 돌려준다."""
    vec = make_vectorizer(cfg)
    X = vec.fit_transform(doc_tokens)
    Q = vec.transform(query_tokens)
    model = make_model(cfg)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", ConvergenceWarning)
        D = model.fit_transform(X)
        Qv = model.transform(Q)
    diag = dict(vocab=len(vec.vocabulary_), empty_queries=int((Q.getnnz(axis=1) == 0).sum()))
    if cfg["model"] == "LSA":
        diag["explained_variance"] = float(model.explained_variance_ratio_.sum())
    if cfg["model"] == "NMF":
        diag.update(n_iter=int(model.n_iter_), reconstruction_err=float(model.reconstruction_err_))
    if cfg["model"] == "LDA":
        diag.update(n_iter=int(model.n_iter_), perplexity=float(model.perplexity(X)))
    diag["converged"] = not any(issubclass(r.category, ConvergenceWarning) for r in rec)
    return np.asarray(D, dtype=np.float64), np.asarray(Qv, dtype=np.float64), diag


def similarity_space(cfg, D, Qv):
    """내적이 곧 유사도가 되도록 바꾼다. 코사인: L2 정규화. 헬링거: 확률분포의 제곱근 (내적 = 바타차리야 계수,
    헬링거 거리와 순위가 반대로 같다)."""
    if cfg.get("similarity") == "hellinger":
        D = np.sqrt(D / D.sum(axis=1, keepdims=True))
        Qv = np.sqrt(Qv / Qv.sum(axis=1, keepdims=True))
        return D, Qv
    return normalize(D), normalize(Qv)


def rank_top_k(D, Qv, unit_ids, k=K, chunk=1000):
    """내적 상위 k. 동점은 corpus 순서 (stable sort). 0 벡터 질문은 corpus 앞 k 개가 나온다 (tfidf.py 와 같다)."""
    result = []
    for s in range(0, Qv.shape[0], chunk):
        S = Qv[s:s + chunk] @ D.T
        order = np.argsort(-S, axis=1, kind="stable")[:, :k]
        result.extend([[unit_ids[j] for j in row] for row in order])
    return result


def score(preds, questions, corpus_ids):
    return ev.evaluate(questions, preds, k=K, corpus_ids=corpus_ids)


def write_preds(path, preds, questions):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps({"question_id": q["question_id"], "retrieved_unit_ids": preds[q["question_id"]]},
                               ensure_ascii=False) + "\n")


# ── 설정 탐색 (validation 만) ───────────────────────────────
def grid_configs(models):
    """LSA 56개 (TF-IDF 8 x 차원 7), NMF 20개 (TF-IDF 4 x 토픽 5), LDA 16개 fit (Count 2 x 토픽 4 x max_iter 2)
    x 유사도 2 = 32개."""
    cfgs = []
    if "LSA" in models:
        cfgs += [dict(model="LSA", sublinear=s, max_df=mdf, min_df=mn, n_components=n)
                 for s, mdf, mn, n in itertools.product([False, True], [1.0, 0.5], [1, 2], [50, 100, 200, 300, 500, 1000, 1500])]
    if "NMF" in models:
        cfgs += [dict(model="NMF", sublinear=s, max_df=mdf, min_df=2, n_components=n)
                 for s, mdf, n in itertools.product([False, True], [1.0, 0.5], [10, 20, 50, 100, 200])]
    if "LDA" in models:
        cfgs += [dict(model="LDA", max_df=mdf, min_df=2, n_components=n, max_iter=it)
                 for mdf, n, it in itertools.product([1.0, 0.5], [10, 20, 50, 100], [20, 50])]
    return cfgs


def expand_similarity(cfg):
    """fit 한 번에 여러 유사도를 채점한다. LDA 만 헬링거를 더 본다."""
    sims = ["cosine", "hellinger"] if cfg["model"] == "LDA" else ["cosine"]
    return [dict(cfg, similarity=s) for s in sims]


GRID_FIELDS = ["model", "sublinear_tf", "max_df", "min_df", "n_components", "max_iter", "similarity",
               "precision3", "recall3", "ndcg3", "vocab", "empty_queries", "converged", "explained_variance",
               "reconstruction_err", "perplexity", "n_iter", "seconds"]


def cmd_grid(args):
    write_environment()
    corpus, val, test = load_all()
    toks = get_tokens(corpus, val, test)
    unit_ids = [d["unit_id"] for d in corpus]
    corpus_ids = set(unit_ids)
    models = [args.model] if args.model else list(MODELS)

    grid_path = OUT / "grid_validation.csv"
    old_rows = []
    if grid_path.exists():  # 한 모델만 다시 돌릴 때 다른 모델의 줄은 남긴다
        with open(grid_path, encoding="utf-8-sig") as f:
            old_rows = [r for r in csv.DictReader(f) if r["model"] not in models]

    rows, cfgs = [], grid_configs(models)
    for i, cfg in enumerate(cfgs, 1):
        t0 = time.time()
        D, Qv, diag = fit_transform(cfg, toks["corpus"], toks["validation"])
        for c in expand_similarity(cfg):
            ranked = rank_top_k(*similarity_space(c, D, Qv), unit_ids)
            res = score({q["question_id"]: r for q, r in zip(val, ranked)}, val, corpus_ids)
            row = dict(model=c["model"], sublinear_tf=c.get("sublinear", ""), max_df=c["max_df"],
                       min_df=c["min_df"], n_components=c["n_components"], max_iter=c.get("max_iter", ""),
                       similarity=c["similarity"], precision3=res["mean_precision"], recall3=res["mean_recall"],
                       ndcg3=res["mean_ndcg"], seconds=round(time.time() - t0, 1), **diag)
            rows.append((row, c))
            print(f"[{i:2d}/{len(cfgs)}] {c['model']} {describe(c):<120} P@3={row['precision3']:.4f} "
                  f"R@3={row['recall3']:.4f} NDCG@3={row['ndcg3']:.4f} ({row['seconds']}s"
                  f"{'' if diag['converged'] else ', not converged'})", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    with open(grid_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=GRID_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(old_rows)
        w.writerows(r for r, _ in rows)

    best_path = OUT / "best_configs.json"
    best = json.loads(best_path.read_text(encoding="utf-8")) if best_path.exists() else {}
    for m in models:
        r, c = max(((r, c) for r, c in rows if r["model"] == m), key=lambda rc: rc[0]["ndcg3"])  # 기준: validation NDCG@3
        best[m] = dict(config=c, validation=dict(precision3=r["precision3"], recall3=r["recall3"], ndcg3=r["ndcg3"]))
    best = {m: best[m] for m in MODELS if m in best}
    best_path.write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n== validation 최고 설정 (NDCG@3 기준) ==")
    print("Model | Key settings | Precision@3 | Recall@3 | NDCG@3")
    for m in models:
        b = best[m]
        D, Qv, _ = fit_transform(b["config"], toks["corpus"], toks["validation"])
        ranked = rank_top_k(*similarity_space(b["config"], D, Qv), unit_ids)
        write_preds(OUT / f"{MODELS[m]}-validation.jsonl", {q["question_id"]: r for q, r in zip(val, ranked)}, val)
        v = b["validation"]
        print(f"{m} | {describe(b['config'])} | {v['precision3']:.4f} | {v['recall3']:.4f} | {v['ndcg3']:.4f}")


# ── test (설정 고정 후 한 번) ───────────────────────────────
def cmd_final(args):
    path = OUT / "best_configs.json"
    if not path.exists():
        sys.exit("best_configs.json 이 없다. 먼저 grid 를 돌려라.")
    best = json.loads(path.read_text(encoding="utf-8"))
    write_environment()
    corpus, val, test = load_all()
    toks = get_tokens(corpus, val, test)
    unit_ids = [d["unit_id"] for d in corpus]
    for m, b in best.items():
        if args.model and m != args.model:
            continue
        D, Qv, _ = fit_transform(b["config"], toks["corpus"], toks["test"])
        ranked = rank_top_k(*similarity_space(b["config"], D, Qv), unit_ids)
        write_preds(OUT / f"{MODELS[m]}-test.jsonl", {q["question_id"]: r for q, r in zip(test, ranked)}, test)
        print(f"쓴 파일: {OUT / (MODELS[m] + '-test.jsonl')}")


# ── 평균 점수 표 ────────────────────────────────────────────
def cmd_summary(_args):
    """저장된 예측 JSONL 을 공통 평가 코드로 채점한다. 새로 검색하지 않는다.
    results/tfidf 의 예측이 있으면 비교용으로 같은 표에 넣는다."""
    best = json.loads((OUT / "best_configs.json").read_text(encoding="utf-8"))
    corpus, val, test = load_all()
    corpus_ids = {d["unit_id"] for d in corpus}

    entries = []  # (모델 이름, 예측 파일 앞부분, 설정 설명)
    tfidf_best = ROOT / "results" / "tfidf" / "best_configs.json"
    if tfidf_best.exists():
        tb = json.loads(tfidf_best.read_text(encoding="utf-8"))
        c = tb["TF-IDF"]["config"]
        entries.append(("TF-IDF (baseline)", ROOT / "results" / "tfidf" / "tfidf",
                        f"shared Kiwi tokenizer, ngram={tuple(c['ngram'])}, sublinear_tf={c['sublinear']}, "
                        f"max_df={c['max_df']}, min_df={c['min_df']}"))
    entries += [(m, OUT / MODELS[m], describe(best[m]["config"])) for m in MODELS if m in best]

    rows = []
    for name, prefix, desc in entries:
        for split, qs in (("validation", val), ("test", test)):
            p = Path(f"{prefix}-{split}.jsonl")
            if not p.exists():
                continue
            preds, _dups = ev.load_predictions(p)
            res = ev.evaluate(qs, preds, k=K, corpus_ids=corpus_ids)
            base = dict(model=name, split=split, key_settings=desc)
            rows.append(dict(base, query_type="ALL", n_questions=res["n_scored"], precision3=res["mean_precision"],
                             recall3=res["mean_recall"], ndcg3=res["mean_ndcg"]))
            for t, v in res["by_query_type"].items():
                rows.append(dict(base, query_type=t, n_questions=v["n"], precision3=v["mean_precision"],
                                 recall3=v["mean_recall"], ndcg3=v["mean_ndcg"]))

    with open(OUT / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    env = (OUT / "environment.txt").read_text(encoding="utf-8").strip().replace("\n", "; ")
    md = ["# LSA, LDA, NMF: mean scores", "",
          "Generated by `python retrieval/topic/topic.py summary` from the saved prediction JSONLs, scored with "
          "`evaluation/evaluation.py` (k=3). Each score is the mean over all questions of the split. "
          "Settings were chosen on validation by NDCG@3 (`grid_validation.csv`, `best_configs.json`); "
          "test was evaluated once with those fixed settings. The TF-IDF row is the baseline from `results/tfidf/` "
          "for comparison.", "", f"Environment: {env}", ""]
    for split, n in (("validation", len(val)), ("test", len(test))):
        md += [f"## {split} ({n:,} questions)", "",
               "| Model | Key settings | Precision@3 | Recall@3 | NDCG@3 |", "|---|---|---|---|---|"]
        md += [f"| {r['model']} | {r['key_settings']} | {r['precision3']:.4f} | {r['recall3']:.4f} | {r['ndcg3']:.4f} |"
               for r in rows if r["split"] == split and r["query_type"] == "ALL"]
        md += ["", f"By query_type ({split}):", "",
               "| Model | query_type | Questions | Precision@3 | Recall@3 | NDCG@3 |", "|---|---|---|---|---|---|"]
        md += [f"| {r['model']} | {r['query_type']} | {r['n_questions']} | {r['precision3']:.4f} | "
               f"{r['recall3']:.4f} | {r['ndcg3']:.4f} |"
               for r in rows if r["split"] == split and r["query_type"] != "ALL"]
        md.append("")
    (OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn, h in (("grid", cmd_grid, "validation 에서 설정 탐색"),
                        ("final", cmd_final, "고정한 설정으로 test 결과 JSONL 생성"),
                        ("summary", cmd_summary, "저장된 예측을 채점해 평균 점수 표 생성")):
        sp = sub.add_parser(name, help=h)
        sp.set_defaults(fn=fn)
        if name != "summary":
            sp.add_argument("--model", choices=list(MODELS), default=None, help="한 모델만 (기본: 셋 다)")
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
