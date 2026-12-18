"""32단계 (CPU, dev 전용): LambdaMART 가 상위 3개에 더 집중하도록 학습 설정을 바꿔 비교한다.

후보 100개·특징·학습 데이터는 step30 (ft-C) 과 똑같이 만들어 캐시 (out/step32_feats.npz) 에 두고, 학습 설정만 바꾼다.
  lambdarank_truncation_level (기본 30) 을 3/6/10/30 으로, 그다음 objective rank_xendcg 를 비교한다.
LightGBM 학습은 seed 마다 조금씩 달라서 (feature_fraction 0.8) 설정마다 seed 3개를 평균내 질문별 NDCG@3 를 만들고,
기준 (truncation 30) 과의 질문별 짝지은 차이로 부트스트랩 95% 구간을 낸다. test 는 쓰지 않는다.
사용:  python experiments/archive/step32_ltr_objective.py
"""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 최종 파이프라인 (experiments/)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import step5_expand as s5  # noqa: E402
import step6_embed_combine as s6  # noqa: E402
import step11_prior as s11  # noqa: E402
import step12_ltr as s12  # noqa: E402
import step30_swap_embedding as s30  # noqa: E402
import lightgbm as lgb  # noqa: E402

OUT = s5.OUT; CACHE = OUT / "step32_feats.npz"
SEEDS = (0, 1, 2)


def features(emb="ft-C"):
    D = s5.Data(); A = s12.attr_arrays(D)
    train_idx, dev_idx = s5.load_split(D)
    dev_qs = [D.val[i] for i in dev_idx]
    tok = lambda idx: [D.t_val[i] for i in idx]
    Yt, Yr, riskvals = s11.labels(D, [D.val[i] for i in train_idx])
    Cd = s5.Components(D, train_idx, dev_qs, tok(dev_idx))
    Pt_d = s11.fit_predict(tok(train_idx), Yt, tok(dev_idx)); Pr_d = s11.fit_predict(tok(train_idx), Yr, tok(dev_idx))
    Xd, yd, cd, names = s12.build(D, Cd, dev_qs, s6.emb_cos(emb, "validation", dev_idx), Pt_d, Pr_d, riskvals, A)
    order = list(train_idx); np.random.RandomState(1).shuffle(order)
    Xs, ys = [], []
    for f in range(5):
        tgt = order[f::5]; fit = [i for i in train_idx if i not in set(tgt)]
        tq = [D.val[i] for i in tgt]
        C = s5.Components(D, fit, tq, tok(tgt))
        Yt_f, Yr_f, _ = s11.labels(D, [D.val[i] for i in fit])
        P1 = s11.fit_predict(tok(fit), Yt_f, tok(tgt)); P2 = s11.fit_predict(tok(fit), Yr_f, tok(tgt))
        X, y, _, _ = s12.build(D, C, tq, s6.emb_cos(emb, "validation", tgt), P1, P2, riskvals, A)
        Xs.append(X); ys.append(y); print(f"  조각 {f + 1}/5", flush=True)
    return D, dev_qs, np.concatenate(Xs), np.concatenate(ys), Xd, cd


def train(X, y, extra, seed):
    n, K, F = X.shape
    ds = lgb.Dataset(X.reshape(-1, F), y.reshape(-1), group=[K] * n)
    p = dict(objective="lambdarank", metric="ndcg", eval_at=[3], verbose=-1, seed=seed, **s30.PARAMS); p.update(extra)
    return lgb.train(p, ds, s30.ROUNDS)


def main():
    D, dev_qs, Xt, yt, Xd, cd = features()
    configs = [("trunc30 (기준)", {}), ("trunc3", dict(lambdarank_truncation_level=3)), ("trunc6", dict(lambdarank_truncation_level=6)),
               ("trunc10", dict(lambdarank_truncation_level=10)), ("rank_xendcg", dict(objective="rank_xendcg"))]
    per, res = {}, {}
    import evaluation as ev
    for name, extra in configs:
        qn = []
        for sd in SEEDS:
            m = train(Xt, yt, extra, sd)
            sc = m.predict(Xd.reshape(-1, Xd.shape[2])).reshape(-1, Xd.shape[1])
            r = s12.ndcg_orders(D, dev_qs, cd, sc); qn.append((r[0], r[1]))
        n3 = np.mean([a for a, _ in qn], 0); r3 = np.mean([b for _, b in qn], 0)
        per[name] = n3; res[name] = dict(ndcg3=n3.tolist(), r3=r3.tolist(), seed_means=[float(a.mean()) for a, _ in qn])
        print(f"{name:<16} N@3 {n3.mean():.4f} (seed별 {', '.join(f'{a.mean():.4f}' for a, _ in qn)})  R@3 {r3.mean():.4f}", flush=True)
    rng = np.random.default_rng(0); base = per[configs[0][0]]
    print("\n기준 (trunc30) 과 질문별 짝지은 차이 (seed 평균, 부트스트랩 95%)")
    for name, _ in configs[1:]:
        d = per[name] - base; bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        print(f"  {name:<14} {d.mean():+.4f}  [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")
    (OUT / "step32_objective_dev.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
