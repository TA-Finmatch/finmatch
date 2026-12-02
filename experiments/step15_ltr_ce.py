"""15단계 (CPU): 5,400 train 행 전체에 '질문을 본 적 없는 cross-encoder 점수' (step14) 를 넣은 LambdaMART.
  dev  : train 5조각 특징 + CE → 학습 → dev 채점 (CE 없는 step12 의 dev 0.355 와 비교). dev 5조각 교차검증도 같이.
  final: dev 에서 고른 설정으로 train 행 + dev 행으로 학습, test 를 한 번 채점 (특징은 step12 final 과 같은 방식).
사용: python3 experiments/step15_ltr_ce.py dev [--ce ce14_scores.jsonl]
      python3 experiments/step15_ltr_ce.py final
"""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step5_expand as s5
import step6_embed_combine as s6
import step11_prior as s11
import step12_ltr as s12
import step13_ltr_features as s13

PARAMS = dict(num_leaves=7, learning_rate=0.05, min_data_in_leaf=50, feature_fraction=0.8, lambda_l2=10.0)
CE_FILE = "ce14_scores.jsonl"


def ce_feats(D, qs, cand, ce_rows):
    g = s13.g1_features(D, qs, cand, ce_rows)
    v = np.where(g["ce_has"] > 0, g["ce"], -np.inf)
    mx = v.max(1, keepdims=True)
    g["ce_gap"] = np.where(g["ce_has"] > 0, g["ce"] - np.where(np.isfinite(mx), mx, 0.0), -9.0)
    return g


def build_rows(D, A, fit, tgt, Eq_fn, riskvals, ce_rows, tok):
    tq = [D.val[i] for i in tgt]
    C = s5.Components(D, fit, tq, tok(tgt))
    Yt, Yr, _ = s11.labels(D, [D.val[i] for i in fit])
    X0, y, cand, names = s12.build(D, C, tq, Eq_fn(tgt), s11.fit_predict(tok(fit), Yt, tok(tgt)), s11.fit_predict(tok(fit), Yr, tok(tgt)), riskvals, A)
    X, nms = s13.stack(X0, names, [ce_feats(D, tq, cand, ce_rows)])
    return X, y, cand, nms, X0.shape[2]


def common():
    D = s5.Data(); A = s12.attr_arrays(D)
    train_idx, dev_idx = s5.load_split(D)
    tok = lambda idx: [D.t_val[i] for i in idx]
    _, _, riskvals = s11.labels(D, [D.val[i] for i in train_idx])
    return D, A, train_idx, dev_idx, tok, riskvals


def train_dev_rows(D, A, train_idx, dev_idx, tok, riskvals, ce_rows):
    Eq = lambda rows: s6.emb_cos("ft-C", "validation", rows)
    order = list(train_idx); np.random.RandomState(1).shuffle(order)
    Xs, ys = [], []
    for f, tgt in enumerate([order[i::5] for i in range(5)]):
        fit = [i for i in train_idx if i not in set(tgt)]
        X, y, _, nms, n0 = build_rows(D, A, fit, tgt, Eq, riskvals, ce_rows, tok)
        Xs.append(X); ys.append(y)
        print(f"  train 조각 {f + 1}/5", flush=True)
    Xd, yd, cd, nms, n0 = build_rows(D, A, train_idx, dev_idx, Eq, riskvals, ce_rows, tok)
    return np.concatenate(Xs), np.concatenate(ys), Xd, yd, cd, nms, n0


def cmd_dev():
    ce_path = s5.OUT / (sys.argv[sys.argv.index("--ce") + 1] if "--ce" in sys.argv else CE_FILE)
    D, A, train_idx, dev_idx, tok, riskvals = common()
    ce_rows = s13.load_ce(ce_path)
    if "--ce" not in sys.argv:
        assert len(ce_rows) >= 7201, f"CE 점수 행이 모자란다 ({len(ce_rows)}개). step14 가 끝까지 돌았는지 확인"
    dev_qs = [D.val[i] for i in dev_idx]
    Xt, yt, Xd, yd, cd, nms, n0 = train_dev_rows(D, A, train_idx, dev_idx, tok, riskvals, ce_rows)
    print(f"CE 점수가 있는 후보 비율: train 행 {Xt[:, :, nms.index('ce_has')].mean():.3f}, dev 행 {Xd[:, :, nms.index('ce_has')].mean():.3f}")
    base = s12.ndcg_orders(D, dev_qs, cd, Xd[:, :, nms.index("s0")])
    print(f"dev: 현재 파이프라인(LTR 없이) N@3 {base[0].mean():.4f}")
    res = {}
    for label, cols in (("CE 없음 (33개, step12)", list(range(n0))), ("CE 포함", list(range(len(nms))))):
        for R in (150, 300, 500):
            m = s12.fit_lgb(Xt[:, :, cols], yt, PARAMS, R)
            sc = m.predict(Xd[:, :, cols].reshape(-1, len(cols))).reshape(-1, Xd.shape[1])
            r = s12.ndcg_orders(D, dev_qs, cd, sc)
            res[(label, R)] = r
            d = r[0] - base[0]
            print(f"  {label:<22} 라운드 {R}: N@3 {r[0].mean():.4f} R@3 {r[1].mean():.4f}  LTR 없음 대비 {d.mean():+.4f} (SE {d.std() / np.sqrt(len(d)):.4f})", flush=True)
    for R in (150, 300, 500):
        a, b = res[("CE 포함", R)][0], res[("CE 없음 (33개, step12)", R)][0]
        d = a - b
        print(f"  라운드 {R}: CE 효과 (같은 라운드, CE 포함 - 없음) {d.mean():+.4f} (쌍체 SE {d.std() / np.sqrt(len(d)):.4f})")
    bestR = max((300, 150, 500), key=lambda R: res[("CE 포함", R)][0].mean())
    m = s12.fit_lgb(Xt, yt, PARAMS, bestR)
    imp = m.feature_importance("gain")
    print(f"선택(dev): CE 포함, 라운드 {bestR}. 특징 중요도:", ", ".join(f"{nms[i]} {imp[i] / imp.sum():.2f}" for i in np.argsort(-imp)[:10]))
    json.dump(dict(rounds=bestR), open(s5.OUT / "step15_chosen.json", "w"))
    sc = m.predict(Xd.reshape(-1, Xd.shape[2])).reshape(-1, Xd.shape[1])
    s12.save_cands(D, dev_qs, cd, sc, "candidates_step15_dev.jsonl")


def cmd_final():
    ce_rows = s13.load_ce(s5.OUT / CE_FILE)
    D, A, train_idx, dev_idx, tok, riskvals = common()
    R = json.load(open(s5.OUT / "step15_chosen.json"))["rounds"]
    Xt, yt, Xd, yd, cd, nms, n0 = train_dev_rows(D, A, train_idx, dev_idx, tok, riskvals, ce_rows)
    m = s12.fit_lgb(np.concatenate([Xt, Xd]), np.concatenate([yt, yd]), PARAMS, R)
    allv = list(range(len(D.val)))
    Yt2, Yr2, _ = s11.labels(D, D.val)
    Ct = s5.Components(D, allv, D.test, D.t_test)
    X0, _, ct, names_t = s12.build(D, Ct, D.test, s6.emb_cos("ft-final-C", "test"),
                                   s11.fit_predict(tok(allv), Yt2, D.t_test), s11.fit_predict(tok(allv), Yr2, D.t_test), riskvals, A)
    X, _ = s13.stack(X0, names_t, [ce_feats(D, D.test, ct, ce_rows)])
    sc = m.predict(X.reshape(-1, X.shape[2])).reshape(-1, X.shape[1])
    base = s12.ndcg_orders(D, D.test, ct, X0[:, :, names_t.index("s0")])
    r = s12.ndcg_orders(D, D.test, ct, sc)
    d = r[0] - base[0]
    print(f"test CE 있는 후보 비율 {X[:, :, nms.index('ce_has')].mean():.3f}")
    print(f"test: step6 최종 N@3 {base[0].mean():.4f} R@3 {base[1].mean():.4f} | LTR+CE N@3 {r[0].mean():.4f} R@3 {r[1].mean():.4f} R@100 {r[2].mean():.3f}  차이 {d.mean():+.4f} (SE {d.std() / np.sqrt(len(d)):.4f})")
    seen = s5.seen_mask(Ct, D.test)
    for nm, sel in (("seen", seen), ("unseen", ~seen)):
        print(f"  {nm:<7} n={int(sel.sum())} N@3 {base[0][sel].mean():.4f} → {r[0][sel].mean():.4f}")
    for g in sorted({q["query_type"] for q in D.test}):
        sel = np.array([q["query_type"] == g for q in D.test])
        print(f"  {g} n={int(sel.sum())} N@3 {base[0][sel].mean():.4f} → {r[0][sel].mean():.4f} | R@3 {base[1][sel].mean():.4f} → {r[1][sel].mean():.4f}")
    s12.save_cands(D, D.test, ct, sc, "candidates_step15_test.jsonl")


if __name__ == "__main__":
    {"dev": cmd_dev, "final": cmd_final}[sys.argv[1]]()
