"""13단계: LambdaMART 특징 그룹 추가 실험 (CPU). step12 의 33개 특징 위에 그룹을 하나씩 더해 dev 에서 효과를 잰다.
  G1 cross-encoder (step9 rr-v2m3) 점수: 옛 파이프라인 상위 30개에만 있다 → 없는 후보는 -9 와 '있음' 표시
  G2 검색 신호: bge-m3-ft, ft-A 임베딩, 원본 bge-m3, 순수 TF-IDF(기본/제안 설정), BM25, LSA 점수와 순위
  G3 조건 일치: step7 의 조건 추출 (위험등급/유형/만기/세제/납입) 과 연금 여부를 후보 속성과 맞춰 본 값
평가: dev 1,000개 질문 단위 5조각 교차검증 (CE 가 train 질문으로 학습돼서 train 행에 CE 점수를 못 쓰기 때문), 조각 나누기를 3번 바꿔 평균.
사용: python experiments/archive/step13_ltr_features.py dev
"""
import re, sys, json
from pathlib import Path
import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 최종 파이프라인 (experiments/)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import step5_expand as s5
import step6_embed_combine as s6
import step7_aux_eval as s7
import step11_prior as s11
import step12_ltr as s12


def bm25_matrix(D, tgt_tokens, k1=1.2, b=0.75):
    cv = CountVectorizer(analyzer=lambda x: x)
    X = cv.fit_transform(D.t_corpus).tocsr().astype(np.float32)
    dl = np.asarray(X.sum(1)).ravel(); avg = dl.mean()
    df = np.asarray((X > 0).sum(0)).ravel(); N = X.shape[0]
    idf = np.log(1 + (N - df + 0.5) / (df + 0.5))
    X = X.tocoo()
    denom = X.data + k1 * (1 - b + b * dl[X.row] / avg)
    W = sparse.csr_matrix((X.data * (k1 + 1) / denom * idf[X.col], (X.row, X.col)), shape=X.shape)
    Q = cv.transform(tgt_tokens).astype(np.float32)
    Q.data[:] = 1.0
    return (Q @ W.T).toarray().astype(np.float32)


def lsa_matrix(D, C, tgt_tokens, dim=200):
    svd = TruncatedSVD(dim, random_state=0)
    Z = svd.fit_transform(C._X)
    Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)
    Q = svd.transform(C._vec.transform(tgt_tokens))
    Q /= np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-9)
    return (Q @ Z.T).astype(np.float32)


def g1_features(D, qs, cand, ce_rows):
    """ce_rows: {question_id: (unit_ids, ce)}. 후보에 CE 점수가 있으면 값과 순위, 없으면 -9 와 표시 0."""
    n, K = cand.shape
    val = np.full((n, K), -9.0); has = np.zeros((n, K)); rk = np.full((n, K), -1.0)
    for i, q in enumerate(qs):
        uids, ce = ce_rows.get(q["question_id"], ([], []))
        m = dict(zip(uids[:len(ce)], ce))
        order = {u: r for r, u in enumerate(sorted(m, key=lambda u: -m[u]))}
        for j in range(K):
            u = D.unit_ids[cand[i, j]]
            if u in m:
                val[i, j], has[i, j], rk[i, j] = m[u], 1.0, order[u]
    return {"ce": val, "ce_has": has, "ce_rank": rk}


def g2_features(D, C, qs, tgt_tokens, cand, emb_rows):
    """emb_rows: {이름: (n,3930) 코사인}. 값과 후보 안 순위."""
    mats = dict(emb_rows)
    mats["tfidf_raw"] = C.orig("base")
    mats["tfidf_prop"] = C.orig("proposal")
    mats["bm25"] = bm25_matrix(D, tgt_tokens)
    mats["lsa"] = lsa_matrix(D, C, tgt_tokens)
    out = {}
    for n, M in mats.items():
        v = np.take_along_axis(M, cand, 1)
        out[n] = v
        out[n + "_rank"] = np.argsort(np.argsort(-v, 1, kind="stable"), 1).astype(float)
    return out


PENSION = re.compile(r"연금|IRP|퇴직|DC형|DB형|노후")


def g3_features(D, qs, cand):
    n, K = cand.shape
    names = ["risk", "type", "maturity", "tax", "pay"]
    out = {f"m_{k}": np.full((n, K), -1.0) for k in names}      # -1 조건 없음, 1 만족, 0 위반
    out["risk_gap"] = np.full((n, K), -1.0)
    out["n_cons"] = np.zeros((n, K)); out["n_viol"] = np.zeros((n, K))
    out["q_pension"] = np.zeros((n, K)); out["cand_pension"] = np.zeros((n, K)); out["pension_match"] = np.full((n, K), -1.0)
    for i, q in enumerate(qs):
        cons = s7.extract_constraints(q["question"])
        qp = 1.0 if PENSION.search(q["question"]) else 0.0
        for j in range(K):
            d = D.corpus[cand[i, j]]
            nv = 0
            for k in names:
                if k in cons:
                    ok = bool(s7.satisfies(k, cons[k][0], d))
                    out[f"m_{k}"][i, j] = 1.0 if ok else 0.0
                    nv += (not ok)
            if "risk" in cons and d["risk_grade"] is not None:
                out["risk_gap"][i, j] = min(abs(float(d["risk_grade"]) - r) for r in cons["risk"][0])
            out["n_cons"][i, j] = len(cons); out["n_viol"][i, j] = nv
            cp = 1.0 if (d["account_type"] == "pension" or d["product_type"] == "퇴직연금") else 0.0
            out["q_pension"][i, j], out["cand_pension"][i, j] = qp, cp
            if qp:
                out["pension_match"][i, j] = cp
    return out


def stack(base_X, base_names, groups):
    cols, names = [base_X], list(base_names)
    for g in groups:
        for n, v in g.items():
            cols.append(v[:, :, None]); names.append(n)
    return np.concatenate(cols, axis=2), names


def cv_eval(D, qs, cand, X, y, params, rounds, seeds=(0, 1, 2)):
    sc_all = []
    for sd in seeds:
        fold = np.random.RandomState(sd).permutation(len(qs)) % 5
        sc = np.zeros(y.shape)
        for f in range(5):
            m = s12.fit_lgb(X[fold != f], y[fold != f], params, rounds)
            sc[fold == f] = m.predict(X[fold == f].reshape(-1, X.shape[2])).reshape(-1, X.shape[1])
        sc_all.append(s12.ndcg_orders(D, qs, cand, sc))
    return np.mean([r[0] for r in sc_all], axis=0), np.mean([r[1] for r in sc_all], axis=0)


def main():
    D = s5.Data(); A = s12.attr_arrays(D)
    train_idx, dev_idx = s5.load_split(D)
    dev_qs = [D.val[i] for i in dev_idx]
    tok = lambda idx: [D.t_val[i] for i in idx]
    Yt, Yr, riskvals = s11.labels(D, [D.val[i] for i in train_idx])
    Cd = s5.Components(D, train_idx, dev_qs, tok(dev_idx))
    Pt = s11.fit_predict(tok(train_idx), Yt, tok(dev_idx)); Pr = s11.fit_predict(tok(train_idx), Yr, tok(dev_idx))
    Xb, y, cand, names = s12.build(D, Cd, dev_qs, s6.emb_cos("ft-C", "validation", dev_idx), Pt, Pr, riskvals, A)
    OUT = s5.OUT
    ce_rows = {r["question_id"]: (r["unit_ids"], r["ce"]) for r in s12.read_jsonl(OUT / "rerank_rr-v2m3_dev.jsonl")} if hasattr(s12, "read_jsonl") else None
    if ce_rows is None:
        ce_rows = {}
        for line in open(OUT / "rerank_rr-v2m3_dev.jsonl", encoding="utf-8"):
            r = json.loads(line); ce_rows[r["question_id"]] = (r["unit_ids"], r["ce"])
    g1 = g1_features(D, dev_qs, cand, ce_rows)
    emb = {"bge-m3-ft": s6.emb_cos("bge-m3-ft", "validation", dev_idx), "ft-A": s6.emb_cos("ft-A", "validation", dev_idx),
           "bge-m3": s6.emb_cos("bge-m3", "validation", dev_idx)}
    g2 = g2_features(D, Cd, dev_qs, tok(dev_idx), cand, emb)
    g3 = g3_features(D, dev_qs, cand)
    print(f"dev 후보 안 CE 점수가 있는 비율: {g1['ce_has'].mean():.3f}; 정답 후보 중 {g1['ce_has'][y == 1].mean():.3f}")
    params = dict(num_leaves=7, learning_rate=0.05, min_data_in_leaf=50, feature_fraction=0.8, lambda_l2=10.0)
    base_s0 = s12.ndcg_orders(D, dev_qs, cand, Xb[:, :, names.index("s0")])
    configs = [("기본 33개", []), ("+G1 CE", [g1]), ("+G2 검색신호", [g2]), ("+G3 조건일치", [g3]),
               ("+G2+G3", [g2, g3]), ("+G1+G2+G3 전부", [g1, g2, g3])]
    print(f"현재 파이프라인(LTR 없이) dev N@3 {base_s0[0].mean():.4f}")
    ref = None
    results = {}
    for nm, gs in configs:
        X, nms = stack(Xb, names, gs)
        n3, r3 = cv_eval(D, dev_qs, cand, X, y, params, 300)
        results[nm] = (n3, X, nms)
        if ref is None:
            ref = n3
        d = n3 - ref
        print(f"  {nm:<14} 특징 {X.shape[2]:>3}개  N@3 {n3.mean():.4f} R@3 {r3.mean():.4f}  기본33 대비 {d.mean():+.4f} (쌍체 SE {d.std() / np.sqrt(len(d)):.4f})", flush=True)
    best = max(results, key=lambda k: results[k][0].mean())
    n3, X, nms = results[best]
    m = s12.fit_lgb(X, y, params, 300)
    imp = m.feature_importance("gain")
    print(f"\n최고: {best}. 특징 중요도 (상위 12):", ", ".join(f"{nms[i]} {imp[i] / imp.sum():.2f}" for i in np.argsort(-imp)[:12]))


def load_ce(path):
    rows = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line); rows[r["question_id"]] = (r["unit_ids"], r["ce"])
    return rows


def final():
    """dev 에서 고른 특징 (기본 33개 + G1) 으로, dev 1,000개 행 전부로 학습한 LambdaMART 를 test 에 한 번 적용한다.
    test 특징: 확장·인기·분류기는 validation 6,400개로, 임베딩은 ft-final-C, CE 는 rerank_rr-v2m3_test.jsonl."""
    D = s5.Data(); A = s12.attr_arrays(D)
    train_idx, dev_idx = s5.load_split(D)
    dev_qs = [D.val[i] for i in dev_idx]
    tok = lambda idx: [D.t_val[i] for i in idx]
    Yt, Yr, riskvals = s11.labels(D, [D.val[i] for i in train_idx])
    Cd = s5.Components(D, train_idx, dev_qs, tok(dev_idx))
    Xb, y, cand, names = s12.build(D, Cd, dev_qs, s6.emb_cos("ft-C", "validation", dev_idx),
                                   s11.fit_predict(tok(train_idx), Yt, tok(dev_idx)), s11.fit_predict(tok(train_idx), Yr, tok(dev_idx)), riskvals, A)
    OUT = s5.OUT
    Xd, nms = stack(Xb, names, [g1_features(D, dev_qs, cand, load_ce(OUT / "rerank_rr-v2m3_dev.jsonl"))])
    params = dict(num_leaves=7, learning_rate=0.05, min_data_in_leaf=50, feature_fraction=0.8, lambda_l2=10.0)
    m = s12.fit_lgb(Xd, y, params, 300)
    allv = list(range(len(D.val)))
    Yt2, Yr2, _ = s11.labels(D, D.val)
    Ct = s5.Components(D, allv, D.test, D.t_test)
    Xt0, yt, ct, names_t = s12.build(D, Ct, D.test, s6.emb_cos("ft-final-C", "test"),
                                     s11.fit_predict(tok(allv), Yt2, D.t_test), s11.fit_predict(tok(allv), Yr2, D.t_test), riskvals, A)
    Xt, _ = stack(Xt0, names_t, [g1_features(D, D.test, ct, load_ce(OUT / "rerank_rr-v2m3_test.jsonl"))])
    sc = m.predict(Xt.reshape(-1, Xt.shape[2])).reshape(-1, Xt.shape[1])
    base = s12.ndcg_orders(D, D.test, ct, Xt0[:, :, names_t.index("s0")])
    r = s12.ndcg_orders(D, D.test, ct, sc)
    d = r[0] - base[0]
    print(f"test 후보 안 CE 점수 비율 {Xt[:, :, -2].mean():.3f}")
    print(f"test: step6 최종 N@3 {base[0].mean():.4f} R@3 {base[1].mean():.4f} | 33개+G1 (dev 행으로 학습) N@3 {r[0].mean():.4f} R@3 {r[1].mean():.4f} R@100 {r[2].mean():.3f}  step6 대비 {d.mean():+.4f} (SE {d.std() / np.sqrt(len(d)):.4f})")
    seen = s5.seen_mask(Ct, D.test)
    for nm, sel in (("seen", seen), ("unseen", ~seen)):
        print(f"  {nm:<7} n={int(sel.sum())} N@3 {base[0][sel].mean():.4f} → {r[0][sel].mean():.4f}")
    for g in sorted({q["query_type"] for q in D.test}):
        sel = np.array([q["query_type"] == g for q in D.test])
        print(f"  {g} n={int(sel.sum())} N@3 {base[0][sel].mean():.4f} → {r[0][sel].mean():.4f} | R@3 {base[1][sel].mean():.4f} → {r[1][sel].mean():.4f}")
    s12.save_cands(D, D.test, ct, sc, "candidates_step13_test.jsonl")


if __name__ == "__main__":
    {"dev": main, "final": final}[sys.argv[1]]()
