"""12단계: LightGBM LambdaMART 로 현재 최고 파이프라인 (step5 + ft-C, δ=4) 후보 상위 100개를 다시 정렬 (CPU).
특징: 성분 점수와 순위 (TF-IDF, 확장, 유형 규칙, 임베딩, 합산), 분류기 유형/위험등급 확률, 위험등급 거리, 상품 인기(정답으로 나온 횟수),
      같은 펀드/유형 후보 수, 상품 속성.
학습 방식 두 가지 (둘 다 dev 로만 평가):
  cv    : dev 1,000개를 질문 단위 5조각 교차검증 (임베딩이 학습에 안 쓴 질문 = 시험 때와 같은 분포)
  train : train 5,400개를 5조각 (확장·인기·분류기는 그 조각을 뺀 나머지로) 으로 특징을 만들어 학습 → dev 채점
          (※ ft-C 임베딩은 train 질문으로 학습돼서 train 행의 임베딩 특징이 실제보다 좋다. 편향이 있다)
사용: python experiments/step12_ltr.py dev
"""
import sys
from pathlib import Path
import numpy as np
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step5_expand as s5
import step6_embed_combine as s6
import step11_prior as s11

RECIPE = s11.RECIPE
NAMES = []


def attr_arrays(D):
    pt = D.doc_type_idx.astype(float)
    risk = np.array([float(d["risk_grade"]) if d["risk_grade"] is not None else -1 for d in D.corpus])
    acct = np.array([["general", "pension", "unknown", "restricted"].index(d["account_type"]) if d["account_type"] in ("general", "pension", "unknown", "restricted") else 4 for d in D.corpus], float)
    tax = np.array([1.0 if d["tax_type"] == "유" else 0.0 for d in D.corpus])
    nomat = np.array([1.0 if d["maturity_type"] == "만기 없음" else 0.0 for d in D.corpus])
    lump = np.array([1.0 if d["payment_type"] == "일시납" else 0.0 for d in D.corpus])
    fids = {f: i for i, f in enumerate(sorted({d["fund_id"] for d in D.corpus}))}
    fund = np.array([fids[d["fund_id"]] for d in D.corpus])
    nprod = np.array([float(d["n_products"]) for d in D.corpus])
    return dict(pt=pt, risk=risk, acct=acct, tax=tax, nomat=nomat, lump=lump, fund=fund, nprod=nprod)


def build(D, C, qs, Eq, Pt, Pr, riskvals, A, K=100):
    S0 = s6.score6(C, RECIPE, {"ft-C": Eq})
    cand = s5.top_ranked(S0, K)
    take = lambda M: np.take_along_axis(M, cand, 1)
    comps = {"s0": S0, "tfidf": s5.rownorm(C.orig("base")), "fus": s5.rownorm(C.fusion("needs")),
             "type": C.types(True, 0.5), "emb": Eq, "embmm": s6.minmax_rows(Eq)}
    cols, names = [], []

    def add(n, v):
        cols.append(v.reshape(len(cand), -1)); names.append(n)

    for n, M in comps.items():
        v = take(M)
        add(n, v)
        add(n + "_rank", np.argsort(np.argsort(-v, 1, kind="stable"), 1).astype(float))
        add(n + "_gap", v - v.max(1, keepdims=True))
    pop = np.array([len(C.unit_qs.get(j, [])) for j in range(len(D.corpus))], float)
    fpop = np.zeros(A["fund"].max() + 1)
    np.add.at(fpop, A["fund"], pop)
    add("pop", np.log1p(pop)[cand]); add("fund_pop", np.log1p(fpop[A["fund"]])[cand])
    ti, ri = D.doc_type_idx, np.array([riskvals.index(d["risk_grade"]) for d in D.corpus])
    add("p_type", Pt[:, ti][np.arange(len(cand))[:, None], cand]); add("p_risk", Pr[:, ri][np.arange(len(cand))[:, None], cand])
    rv = np.array(riskvals, float)
    w = Pr / np.maximum(Pr.sum(1, keepdims=True), 1e-9)
    exp_risk = (w * rv[None, :]).sum(1, keepdims=True)
    add("risk_dist", np.abs(A["risk"][cand] - exp_risk))
    for n in ("pt", "risk", "acct", "tax", "nomat", "lump", "nprod"):
        add(n, A[n][cand])
    fund_c = A["fund"][cand]
    same_fund = np.array([[(fund_c[i, :10] == fund_c[i, j]).sum() for j in range(K)] for i in range(len(cand))], float)
    add("same_fund_top10", same_fund)
    t10 = ti[cand][:, :10]
    share = np.array([[(t10[i] == ti[cand[i, j]]).mean() for j in range(K)] for i in range(len(cand))])
    add("type_share_top10", share)
    r10 = A["risk"][cand][:, :10]
    add("risk_share_top10", np.array([[(r10[i] == A["risk"][cand[i, j]]).mean() for j in range(K)] for i in range(len(cand))]))
    X = np.stack(cols, axis=2)
    y = np.array([[u in set(q["reference_unit_ids"]) for u in (D.unit_ids[j] for j in cand[i])] for i, q in enumerate(qs)], int)
    return X, y, cand, names


def ndcg_orders(D, qs, cand, scores):
    from collections import defaultdict
    n3, r3, r100 = [], [], []
    import evaluation as ev
    for q, c, s in zip(qs, cand, scores):
        top = [D.unit_ids[j] for j in c[np.argsort(-s, kind="stable")]]
        g = set(q["reference_unit_ids"])
        n3.append(ev.ndcg_at_k(top, g, 3)); r3.append(ev.recall_at_k(top, g, 3)); r100.append(ev.recall_at_k(top, g, 100))
    return np.array(n3), np.array(r3), np.array(r100)


def fit_lgb(X, y, params, rounds):
    n, K, F = X.shape
    ds = lgb.Dataset(X.reshape(-1, F), y.reshape(-1), group=[K] * n)
    return lgb.train(dict(objective="lambdarank", metric="ndcg", eval_at=[3], verbose=-1, seed=0, **params), ds, rounds)


def cmd_dev():
    D = s5.Data()
    A = attr_arrays(D)
    train_idx, dev_idx = s5.load_split(D)
    dev_qs = [D.val[i] for i in dev_idx]
    Yt, Yr, riskvals = s11.labels(D, [D.val[i] for i in train_idx])
    tok = lambda idx: [D.t_val[i] for i in idx]
    # dev 특징 (확장·인기·분류기는 train 5,400개로)
    Cd = s5.Components(D, train_idx, dev_qs, tok(dev_idx))
    Pt_d = s11.fit_predict(tok(train_idx), Yt, tok(dev_idx)); Pr_d = s11.fit_predict(tok(train_idx), Yr, tok(dev_idx))
    Ed = s6.emb_cos("ft-C", "validation", dev_idx)
    Xd, yd, cd, names = build(D, Cd, dev_qs, Ed, Pt_d, Pr_d, riskvals, A)
    base = ndcg_orders(D, dev_qs, cd, Xd[:, :, names.index("s0")])
    print(f"dev 기준 (현재 최고): N@3 {base[0].mean():.4f} R@3 {base[1].mean():.4f} R@100 {base[2].mean():.3f}  (후보 {Xd.shape[1]}개, 특징 {len(names)}개)")
    grid = [dict(num_leaves=7, learning_rate=0.05, min_data_in_leaf=50, feature_fraction=0.8, lambda_l2=10.0),
            dict(num_leaves=15, learning_rate=0.05, min_data_in_leaf=30, feature_fraction=0.8, lambda_l2=10.0)]
    rounds_grid = (100, 300)
    # ── (1) dev 교차검증 ──
    rng = np.random.RandomState(0)
    fold = rng.permutation(len(dev_qs)) % 5
    print("\n== (cv) dev 5조각 교차검증 ==")
    best = None
    for pi, p in enumerate(grid):
        for R in rounds_grid:
            sc = np.zeros(yd.shape)
            for f in range(5):
                m = fit_lgb(Xd[fold != f], yd[fold != f], p, R)
                sc[fold == f] = m.predict(Xd[fold == f].reshape(-1, Xd.shape[2])).reshape(-1, Xd.shape[1])
            r = ndcg_orders(D, dev_qs, cd, sc)
            d = r[0] - base[0]
            print(f"  leaves {p['num_leaves']} rounds {R}: N@3 {r[0].mean():.4f} R@3 {r[1].mean():.4f}  기준 대비 {d.mean():+.4f} (쌍체 SE {d.std() / np.sqrt(len(d)):.4f})")
            if best is None or r[0].mean() > best[0]:
                best = (r[0].mean(), p, R)
    # 중요도 (전체 dev 로 학습)
    m = fit_lgb(Xd, yd, best[1], best[2])
    imp = m.feature_importance("gain")
    print("  특징 중요도 (gain, 상위 10):", ", ".join(f"{names[i]} {imp[i] / imp.sum():.2f}" for i in np.argsort(-imp)[:10]))
    # ── (2) train 5,400 (조각별 특징) → dev ──
    print("\n== (train) train 5조각 특징으로 학습 → dev 채점 ==")
    order = list(train_idx); np.random.RandomState(1).shuffle(order)
    folds = [order[i::5] for i in range(5)]
    Xs, ys = [], []
    for f, tgt in enumerate(folds):
        fit = [i for i in train_idx if i not in set(tgt)]
        tq = [D.val[i] for i in tgt]
        C = s5.Components(D, fit, tq, tok(tgt))
        Yt_f, Yr_f, _ = s11.labels(D, [D.val[i] for i in fit])
        P1 = s11.fit_predict(tok(fit), Yt_f, tok(tgt)); P2 = s11.fit_predict(tok(fit), Yr_f, tok(tgt))
        X, y, _, _ = build(D, C, tq, s6.emb_cos("ft-C", "validation", tgt), P1, P2, riskvals, A)
        Xs.append(X); ys.append(y)
        print(f"  조각 {f + 1}/5 특징 완료", flush=True)
    Xt, yt = np.concatenate(Xs), np.concatenate(ys)
    for p in grid:
        for R in rounds_grid:
            m = fit_lgb(Xt, yt, p, R)
            sc = m.predict(Xd.reshape(-1, Xd.shape[2])).reshape(-1, Xd.shape[1])
            r = ndcg_orders(D, dev_qs, cd, sc)
            d = r[0] - base[0]
            print(f"  leaves {p['num_leaves']} rounds {R}: N@3 {r[0].mean():.4f} R@3 {r[1].mean():.4f}  기준 대비 {d.mean():+.4f} (쌍체 SE {d.std() / np.sqrt(len(d)):.4f})")


def cmd_final():
    """dev 에서 고른 방식 (train 조각 특징 → 학습, leaves 7, 300 라운드) 을 validation 6,400개 전부로 되풀이하고 test 를 채점한다."""
    D = s5.Data()
    A = attr_arrays(D)
    allv = list(range(len(D.val)))
    tok = lambda idx: [D.t_val[i] for i in idx]
    Yt, Yr, riskvals = s11.labels(D, D.val)
    order = list(allv); np.random.RandomState(1).shuffle(order)
    folds = [order[i::5] for i in range(5)]
    Xs, ys = [], []
    for f, tgt in enumerate(folds):
        fit = [i for i in allv if i not in set(tgt)]
        tq = [D.val[i] for i in tgt]
        C = s5.Components(D, fit, tq, tok(tgt))
        Yt_f, Yr_f, _ = s11.labels(D, [D.val[i] for i in fit])
        P1 = s11.fit_predict(tok(fit), Yt_f, tok(tgt)); P2 = s11.fit_predict(tok(fit), Yr_f, tok(tgt))
        X, y, _, _ = build(D, C, tq, s6.emb_cos("ft-final-C", "validation", tgt), P1, P2, riskvals, A)
        Xs.append(X); ys.append(y)
        print(f"  조각 {f + 1}/5 특징 완료", flush=True)
    m = fit_lgb(np.concatenate(Xs), np.concatenate(ys), dict(num_leaves=7, learning_rate=0.05, min_data_in_leaf=50, feature_fraction=0.8, lambda_l2=10.0), 300)
    Ct = s5.Components(D, allv, D.test, D.t_test)
    Pt = s11.fit_predict(tok(allv), Yt, D.t_test); Pr = s11.fit_predict(tok(allv), Yr, D.t_test)
    Xt, yt, ct, names = build(D, Ct, D.test, s6.emb_cos("ft-final-C", "test"), Pt, Pr, riskvals, A)
    sc = m.predict(Xt.reshape(-1, Xt.shape[2])).reshape(-1, Xt.shape[1])
    base = ndcg_orders(D, D.test, ct, Xt[:, :, names.index("s0")])
    r = ndcg_orders(D, D.test, ct, sc)
    d = r[0] - base[0]
    print(f"test: 기준(step6 최종) N@3 {base[0].mean():.4f} R@3 {base[1].mean():.4f} R@100 {base[2].mean():.3f}")
    print(f"      LambdaMART      N@3 {r[0].mean():.4f} R@3 {r[1].mean():.4f} R@100 {r[2].mean():.3f}  차이 {d.mean():+.4f} (쌍체 SE {d.std() / np.sqrt(len(d)):.4f})")
    seen = s5.seen_mask(Ct, D.test)
    for nm, sel in (("seen", seen), ("unseen", ~seen)):
        print(f"  {nm:<7} n={int(sel.sum())} 기준 N@3 {base[0][sel].mean():.4f} → LTR {r[0][sel].mean():.4f}")
    for g in sorted({q["query_type"] for q in D.test}):
        sel = np.array([q["query_type"] == g for q in D.test])
        print(f"  {g[:6]} n={int(sel.sum())} 기준 N@3 {base[0][sel].mean():.4f} → LTR {r[0][sel].mean():.4f}")
    imp = m.feature_importance("gain")
    print("특징 중요도:", ", ".join(f"{names[i]} {imp[i] / imp.sum():.2f}" for i in np.argsort(-imp)[:10]))


if __name__ == "__main__":
    {"dev": cmd_dev, "final": cmd_final}[sys.argv[1]]()
