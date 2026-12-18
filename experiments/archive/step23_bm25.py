"""23단계 (CPU, dev 전용): TF-IDF 자리에 BM25 를 넣어 본다. test.jsonl 은 열지 않는다 (step33.DevData).

세 가지 모드 (모두 dev 1,000개, 원래 라벨 reference_unit_ids, evaluation.py 의 recall_at_k / ndcg_at_k):
  alone   BM25 단독 (N-gram 1~3, 1-gram) 의 k1·b 를 dev NDCG@3 로 고르고 TF-IDF N-gram 단독 (1단계 기준선) 과 비교
  stage1  1단계 점수식 (step5/6) 의 글 점수를 TF-IDF → BM25 로 바꾸고 λ(확장)·β(유형)·δ(ft-C 임베딩) 를 dev 로 다시 고른다
            * 바꾸는 것: 상품 글 점수 (C.orig) 와 확장 글 점수 (C.fusion, train 질문의 '첫 문장 뺀' 글) 둘 다 BM25
            * 행: BM25+유형, BM25+확장+유형, 각각 ft-C 임베딩 있음/없음. 같은 행의 TF-IDF 판도 같은 격자로 다시 골라 함께 적는다
  ltr     stage1 에서 고른 BM25 판 (확장+유형+ft-C) 을 1단계로 써서 step12 LambdaMART (train 방식, leaves 7, 300라운드,
          seed 0·1·2) 를 train 5,400개로 다시 학습 → dev 채점. TF-IDF 판 (step30/33 B0 와 같은 설정) 도 같은 코드로 다시 돌린다.
BM25: Kiwi 토큰 (1단계와 같은 캐시), 문서 쪽 n-gram 은 조각 안에서만, idf = log(1 + (N - df + .5)/(df + .5)),
      질문 쪽 낱말은 한 번만 센다 (step13 의 bm25_matrix 와 같음). max_df 같은 낱말 거르기는 하지 않는다.
설정 선택은 모두 dev NDCG@3 (전체) 로 하고 같은 dev 로 채점한다 (선택 편향 있음, 표준오차 약 ±0.013).
출력: out/step23_bm25_<모드>_dev.json (지표 표 + 고른 설정), 후보 파일 out/candidates_step23_<이름>_dev.jsonl
사용:  python experiments/archive/step23_bm25.py alone | stage1 | ltr
       (macOS 에서 lightgbm 이 libomp 를 못 찾으면 DYLD_LIBRARY_PATH=.venv/lib/python3.9/site-packages/sklearn/.dylibs)
"""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 최종 파이프라인 (experiments/)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import step5_expand as s5  # noqa: E402
import step6_embed_combine as s6  # noqa: E402
import step33_neighbor_feats as s33  # noqa: E402
import evaluation as ev  # noqa: E402
from step2_embeddings import write_jsonl  # noqa: E402

OUT = s5.OUT
KS = (3, 5, 10, 20)
NGRAMS = {"N-gram(1~3)": (1, 3), "1-gram": (1, 1)}
K1S = (0.6, 0.9, 1.2, 1.5, 2.0, 3.0, 5.0)
BS = (0.3, 0.5, 0.75, 0.9, 1.0)
LAMS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
BETAS = (0.0, 0.25, 0.5, 1.0, 2.0, 3.0)
DELTAS = (0.0, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0)


# ── 지표 ────────────────────────────────────────────────────
def metrics_from_orders(qs, ranked_ids):
    """ranked_ids: 질문마다 unit_id 순위 목록 (100개 이상). R@3/5/10/20, NDCG@3/5/10/20, R@100 (질문 평균)."""
    acc = {f"R@{k}": [] for k in KS} | {f"NDCG@{k}": [] for k in KS} | {"R@100": []}
    for q, top in zip(qs, ranked_ids):
        g = set(q["reference_unit_ids"])
        for k in KS:
            acc[f"R@{k}"].append(ev.recall_at_k(top, g, k)); acc[f"NDCG@{k}"].append(ev.ndcg_at_k(top, g, k))
        acc["R@100"].append(ev.recall_at_k(top, g, 100))
    out = {k: float(np.mean(v)) for k, v in acc.items()}
    out["se_NDCG@3"] = float(np.std(acc["NDCG@3"]) / np.sqrt(len(qs)))
    out["_n3"] = acc["NDCG@3"]
    return out


def metrics_S(D, qs, S):
    order = s5.top_ranked(S, 100)
    return metrics_from_orders(qs, [[D.unit_ids[j] for j in o] for o in order])


def line(name, m):
    return (f"{name:<44} R@3 {m['R@3']:.4f} R@5 {m['R@5']:.4f} R@10 {m['R@10']:.4f} R@20 {m['R@20']:.4f} | "
            f"N@3 {m['NDCG@3']:.4f} N@5 {m['NDCG@5']:.4f} N@10 {m['NDCG@10']:.4f} N@20 {m['NDCG@20']:.4f} | R@100 {m['R@100']:.4f}")


def clean(m):
    return {k: v for k, v in m.items() if not k.startswith("_")}


# ── BM25 ────────────────────────────────────────────────────
class BM25:
    """docs: 토큰 목록 또는 조각(토큰 목록)들의 목록. 한 번 세어 두고 k1·b 만 바꿔 가중치를 다시 만든다."""

    def __init__(self, docs, ngram):
        self.cv = CountVectorizer(analyzer=s5.seg_analyzer(*ngram), lowercase=False)
        X = self.cv.fit_transform(docs).tocsr().astype(np.float32)
        self.dl = np.asarray(X.sum(1)).ravel()
        nz = self.dl > 0
        self.avg = self.dl[nz].mean() if nz.any() else 1.0          # 빈 문서 (확장 글이 없는 상품) 는 평균 길이에서 뺀다
        df = np.asarray((X > 0).sum(0)).ravel(); N = int(nz.sum())
        self.idf = np.log(1 + (N - df + 0.5) / (df + 0.5)).astype(np.float32)
        self.X = X.tocoo()
        self._W = {}

    def W(self, k1, b):
        if (k1, b) not in self._W:
            X = self.X
            denom = X.data + k1 * (1 - b + b * self.dl[X.row] / self.avg)
            self._W[(k1, b)] = sparse.csr_matrix((X.data * (k1 + 1) / denom * self.idf[X.col], (X.row, X.col)), shape=X.shape).T.tocsr()
        return self._W[(k1, b)]

    def query(self, tokens):
        Q = self.cv.transform(tokens).astype(np.float32).tocsr()
        Q.data[:] = 1.0
        return Q

    def score(self, Q, k1, b):
        WT = self.W(k1, b)
        return np.vstack([(Q[s:s + 500] @ WT).toarray() for s in range(0, Q.shape[0], 500)]).astype(np.float32)


_CORPUS_BM25 = {}


def corpus_bm25(D, ngram):
    if ngram not in _CORPUS_BM25:
        _CORPUS_BM25[ngram] = BM25(D.t_corpus, ngram)
    return _CORPUS_BM25[ngram]


class BM25Components(s5.Components):
    """s5.Components 와 같지만 orig('base') 와 fusion(src) 이 BM25 점수다 (유형·kNN 등 나머지는 그대로)."""

    def __init__(self, D, fit_idx, tgt_qs, tgt_tokens, ngram, k1, b):
        super().__init__(D, fit_idx, tgt_qs, tgt_tokens)
        self.ngram, self.k1, self.b = ngram, k1, b

    def orig(self, cfg_name="base"):
        if cfg_name != "base":
            return super().orig(cfg_name)

        def f():
            bm = corpus_bm25(self.D, self.ngram)
            return bm.score(bm.query(self.tgt_tokens), self.k1, self.b)
        return self.get(("bm25orig", self.ngram, self.k1, self.b), f)

    def fusion(self, src):
        def f():
            tk = self._src_tokens(src)
            docs = [[tk[i] for i in self.unit_qs.get(j, [])] for j in range(len(self.D.corpus))]
            bm = BM25(docs, self.ngram)
            return bm.score(bm.query(self.tgt_tokens), self.k1, self.b)
        return self.get(("bm25fusion", src, self.ngram, self.k1, self.b), f)


# ── alone ───────────────────────────────────────────────────
def dev_setup():
    D = s33.DevData()
    train_idx, dev_idx = s5.load_split(D)
    dev_qs = [D.val[i] for i in dev_idx]
    assert len(dev_qs) == 1000 and not D.test
    return D, train_idx, dev_idx, dev_qs


def choose_k1b(D, dev_qs, dev_tok, ngram):
    bm = corpus_bm25(D, ngram)
    Q = bm.query(dev_tok)
    grid = []
    for k1, b in itertools.product(K1S, BS):
        m = metrics_S(D, dev_qs, bm.score(Q, k1, b))
        grid.append(dict(k1=k1, b=b, NDCG3=m["NDCG@3"], R3=m["R@3"]))
    best = max(grid, key=lambda x: x["NDCG3"])
    return best, grid


def cmd_alone():
    D, train_idx, dev_idx, dev_qs = dev_setup()
    dev_tok = [D.t_val[i] for i in dev_idx]
    C = s5.Components(D, train_idx, dev_qs, dev_tok)
    rows, chosen = {}, {}
    rows["TF-IDF N-gram(1~3) 단독"] = metrics_S(D, dev_qs, C.orig("base"))
    for nm, ng in NGRAMS.items():
        best, grid = choose_k1b(D, dev_qs, dev_tok, ng)
        bm = corpus_bm25(D, ng)
        S = bm.score(bm.query(dev_tok), best["k1"], best["b"])
        rows[f"BM25 {nm} 단독"] = m = metrics_S(D, dev_qs, S)
        chosen[nm] = dict(k1=best["k1"], b=best["b"], grid=grid)
        m1 = metrics_S(D, dev_qs, bm.score(bm.query(dev_tok), 1.2, 0.75))
        rows[f"BM25 {nm} 단독 (기본값 k1=1.2, b=0.75)"] = m1
        order = s5.top_ranked(S, 100)
        tag = "ngram" if ng == (1, 3) else "1gram"
        write_jsonl(OUT / f"candidates_step23_bm25-{tag}_dev.jsonl",
                    [dict(question_id=q["question_id"], unit_ids=[D.unit_ids[j] for j in o], scores=[round(float(S[i, j]), 6) for j in o])
                     for i, (q, o) in enumerate(zip(dev_qs, order))])
    print("== dev 1,000: 글 점수 단독 ==")
    for n, m in rows.items():
        print(line(n, m))
    for nm, c in chosen.items():
        print(f"  {nm}: k1={c['k1']}, b={c['b']} (격자 k1 {K1S} × b {BS}, dev NDCG@3)")
    (OUT / "step23_bm25_alone_dev.json").write_text(json.dumps(dict(rows={k: clean(v) for k, v in rows.items()}, chosen=chosen),
                                                               ensure_ascii=False, indent=2), encoding="utf-8")
    print("저장: out/step23_bm25_alone_dev.json")


# ── stage1 ──────────────────────────────────────────────────
def grid_search(D, dev_qs, C, E, lams, betas, deltas):
    """score6 의 λ·β·δ 격자에서 dev NDCG@3 최고. λ=0 이면 확장 없음."""
    best = None
    for lam, beta, d in itertools.product(lams, betas, deltas):
        r = dict(base="orig", beta=beta)
        if lam:
            r.update(lam=lam, exp_src="needs")
        if d:
            r["delta"] = {"ft-C": d}
        m = metrics_S(D, dev_qs, s6.score6(C, r, E))
        if best is None or m["NDCG@3"] > best[1]["NDCG@3"] + 1e-12:
            best = (dict(lam=lam, beta=beta, delta=d), m, r)
    return best


ROWS = [("+ 유형 가중치", (0.0,), BETAS, (0.0,)),
        ("+ 질문 확장 + 유형 가중치", LAMS, BETAS, (0.0,)),
        ("+ 유형 가중치 + 미세조정 KURE-v1 임베딩", (0.0,), BETAS, DELTAS),
        ("+ 질문 확장 + 유형 가중치 + 미세조정 KURE-v1 임베딩", LAMS, BETAS, DELTAS)]


def cmd_stage1():
    D, train_idx, dev_idx, dev_qs = dev_setup()
    dev_tok = [D.t_val[i] for i in dev_idx]
    alone = json.loads((OUT / "step23_bm25_alone_dev.json").read_text(encoding="utf-8"))["chosen"]
    E = {"ft-C": s6.emb_cos("ft-C", "validation", dev_idx)}
    comps = {"TF-IDF N-gram(1~3)": s5.Components(D, train_idx, dev_qs, dev_tok)}
    for nm, ng in NGRAMS.items():
        comps[f"BM25 {nm} (k1={alone[nm]['k1']}, b={alone[nm]['b']})"] = BM25Components(
            D, train_idx, dev_qs, dev_tok, ng, alone[nm]["k1"], alone[nm]["b"])
    rows, chosen = {}, {}
    # 기존 파이프라인 설정 그대로 (step11 RECIPE: λ=1, β=1, δ=4) 도 참고로
    t0 = time.time()
    for text, C in comps.items():
        for rn, lams, betas, deltas in ROWS:
            hp, m, r = grid_search(D, dev_qs, C, E, lams, betas, deltas)
            name = f"{text} {rn}"
            rows[name], chosen[name] = m, hp
            print(line(name, m) + f"  [λ={hp['lam']} β={hp['beta']} δ={hp['delta']}]", flush=True)
        m = metrics_S(D, dev_qs, s6.score6(C, dict(s6.BEST5, beta=1.0, delta={"ft-C": 4.0}), E))
        rows[f"{text} + 확장 + 유형 + 미세조정 KURE-v1 (기존 값 λ=1 β=1 δ=4 고정)"] = m
        print(line(f"{text} 기존 값 λ=1 β=1 δ=4", m), flush=True)
    print(f"({time.time() - t0:.0f}초)")
    # BM25 쪽 최종 설정 (LambdaMART 1단계로 쓸 것): N-gram/1-gram 중 '확장+유형+임베딩' 행의 dev NDCG@3 가 높은 쪽
    full = [(n, rows[n]["NDCG@3"]) for n in rows if n.startswith("BM25") and n.endswith(ROWS[3][0])]
    best_name = max(full, key=lambda x: x[1])[0]
    nm = "N-gram(1~3)" if "N-gram" in best_name else "1-gram"
    ltr_cfg = dict(ngram=list(NGRAMS[nm]), k1=alone[nm]["k1"], b=alone[nm]["b"], **chosen[best_name], row=best_name)
    print("LambdaMART 1단계로 쓸 BM25 설정:", ltr_cfg)
    C = comps[[k for k in comps if k.startswith(f"BM25 {nm}")][0]]
    S = s6.score6(C, dict(base="orig", lam=ltr_cfg["lam"], exp_src="needs", beta=ltr_cfg["beta"], delta={"ft-C": ltr_cfg["delta"]}), E)
    order = s5.top_ranked(S, 100)
    write_jsonl(OUT / "candidates_step23_bm25-stage1_dev.jsonl",
                [dict(question_id=q["question_id"], unit_ids=[D.unit_ids[j] for j in o], scores=[round(float(S[i, j]), 6) for j in o])
                 for i, (q, o) in enumerate(zip(dev_qs, order))])
    (OUT / "step23_bm25_stage1_dev.json").write_text(json.dumps(dict(rows={k: clean(v) for k, v in rows.items()}, chosen=chosen,
                                                                     ltr_stage1=ltr_cfg, grid=dict(lam=LAMS, beta=BETAS, delta=DELTAS)),
                                                                ensure_ascii=False, indent=2), encoding="utf-8")
    print("저장: out/step23_bm25_stage1_dev.json, candidates_step23_bm25-stage1_dev.jsonl")


# ── ltr ─────────────────────────────────────────────────────
def cmd_ltr():
    import step11_prior as s11
    import step12_ltr as s12
    import step32_ltr_objective as s32
    D, train_idx, dev_idx, dev_qs = dev_setup()
    A = s12.attr_arrays(D)
    tok = lambda idx: [D.t_val[i] for i in idx]
    cfg = json.loads((OUT / "step23_bm25_stage1_dev.json").read_text(encoding="utf-8"))["ltr_stage1"]
    bm_recipe = dict(base="orig", lam=cfg["lam"], exp_src="needs", beta=cfg["beta"], delta={"ft-C": cfg["delta"]})
    if not cfg["lam"]:
        bm_recipe.pop("lam"); bm_recipe.pop("exp_src")
    tf_recipe = s11.RECIPE
    variants = {"TF-IDF": (tf_recipe, lambda fit, qs, tk: s5.Components(D, fit, qs, tk)),
                "BM25": (bm_recipe, lambda fit, qs, tk: BM25Components(D, fit, qs, tk, tuple(cfg["ngram"]), cfg["k1"], cfg["b"]))}
    Yt, Yr, riskvals = s11.labels(D, [D.val[i] for i in train_idx])
    Pt_d = s11.fit_predict(tok(train_idx), Yt, tok(dev_idx)); Pr_d = s11.fit_predict(tok(train_idx), Yr, tok(dev_idx))
    order = list(train_idx); np.random.RandomState(1).shuffle(order)
    folds = [order[f::5] for f in range(5)]
    fold_p = []
    for tgt in folds:
        fit = [i for i in train_idx if i not in set(tgt)]
        Yt_f, Yr_f, _ = s11.labels(D, [D.val[i] for i in fit])
        fold_p.append((fit, s11.fit_predict(tok(fit), Yt_f, tok(tgt)), s11.fit_predict(tok(fit), Yr_f, tok(tgt))))
    out = {}
    for vn, (recipe, mkC) in variants.items():
        s12.RECIPE = recipe                                    # build() 의 1단계 점수식 (s0) 과 후보 100개를 이 설정으로
        Cd = mkC(train_idx, dev_qs, tok(dev_idx))
        Xd, yd, cd, names = s12.build(D, Cd, dev_qs, s6.emb_cos("ft-C", "validation", dev_idx), Pt_d, Pr_d, riskvals, A)
        Xs, ys = [], []
        for f, tgt in enumerate(folds):
            fit, P1, P2 = fold_p[f]
            tq = [D.val[i] for i in tgt]
            X, y, _, _ = s12.build(D, mkC(fit, tq, tok(tgt)), tq, s6.emb_cos("ft-C", "validation", tgt), P1, P2, riskvals, A)
            Xs.append(X); ys.append(y)
            print(f"  [{vn}] 조각 {f + 1}/5", flush=True)
        Xt, yt = np.concatenate(Xs), np.concatenate(ys)
        ids = lambda sc: [[D.unit_ids[j] for j in c[np.argsort(-s, kind="stable")]] for c, s in zip(cd, sc)]
        st1 = metrics_from_orders(dev_qs, ids(Xd[:, :, names.index("s0")]))
        seeds = []
        for sd in s32.SEEDS:
            m = s32.train(Xt, yt, {}, sd)
            sc = m.predict(Xd.reshape(-1, Xd.shape[2])).reshape(-1, Xd.shape[1])
            seeds.append(metrics_from_orders(dev_qs, ids(sc)))
            if sd == 0:
                write_jsonl(OUT / f"candidates_step23_ltr-{vn.lower().replace('-', '')}_dev.jsonl",
                            [dict(question_id=q["question_id"], unit_ids=u) for q, u in zip(dev_qs, ids(sc))])
        avg = {k: float(np.mean([s[k] for s in seeds])) for k in seeds[0] if not k.startswith("_")}
        n3 = np.mean([s["_n3"] for s in seeds], 0)
        out[vn] = dict(stage1=clean(st1), ltr_seed_mean=avg, ltr_seeds=[clean(s) for s in seeds], n3_seedmean=n3.tolist(),
                       recipe=recipe, n_feats=len(names))
        print(line(f"{vn} 1단계 (LambdaMART 전)", st1), flush=True)
        print(line(f"{vn} LambdaMART (seed 0·1·2 평균)", avg) + "  seed별 N@3 " + ", ".join(f"{s['NDCG@3']:.4f}" for s in seeds), flush=True)
    d = np.array(out["BM25"]["n3_seedmean"]) - np.array(out["TF-IDF"]["n3_seedmean"])
    rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
    out["diff_bm25_minus_tfidf_ndcg3"] = dict(mean=float(d.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    print(f"BM25 − TF-IDF (LambdaMART, seed 평균 질문별 NDCG@3): {d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")
    out["bm25_stage1_cfg"] = cfg
    (OUT / "step23_bm25_ltr_dev.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("저장: out/step23_bm25_ltr_dev.json, candidates_step23_ltr-{tfidf,bm25}_dev.jsonl")


if __name__ == "__main__":
    {"alone": cmd_alone, "stage1": cmd_stage1, "ltr": cmd_ltr}[sys.argv[1]]()
