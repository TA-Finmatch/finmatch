"""33단계 (CPU, dev 전용): 비슷한 과거 질문에서 이 상품이 정답이었는지를 후보별 특징으로 추가해 LambdaMART 를 다시 학습한다.

질문 유사도는 파인튜닝하지 않은 kure-v1 질문 임베딩의 코사인으로 구한다 (ft-C 는 train 질문으로 학습돼 train 행의 유사도가 정답 쪽으로 치우친다).
지원 질문 = 그 행의 특징을 만들 때 쓰는 집합 (dev 행: train 5,400개, train 조각 행: 그 조각을 뺀 나머지) 이므로 자기 질문은 자동으로 빠진다.
후보 A 마다 3개 특징:
  nb_max   : A 가 정답이었던 지원 질문들 중 현재 질문과의 최대 유사도 (없으면 0)
  nb_top3  : 그런 질문 중 가장 비슷한 3개의 평균 유사도 (3개 미만이면 있는 만큼, 없으면 0)
  nb_frac  : 가장 비슷한 지원 질문 20개 중 A 를 정답으로 가진 비율
(지원 질문에 A 가 없으면 세 값은 0 이고, 기존 점수는 다른 특징으로 그대로 남아 있다.)
기준 (특징 추가 없음) 과 같은 seed 3개 평균으로 질문별 NDCG@3 를 비교한다. test 는 쓰지 않는다.
사용:  python experiments/step33_neighbor_feats.py
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step5_expand as s5  # noqa: E402
import step6_embed_combine as s6  # noqa: E402
import step11_prior as s11  # noqa: E402
import step12_ltr as s12  # noqa: E402
import step32_ltr_objective as s32  # noqa: E402

OUT = s5.OUT
NB = "kure-v1"
KNN = 20


def neighbor_feats(D, Qemb, support, target, cand):
    """Qemb: (전체 질문, d) 정규화된 질문 임베딩. support/target: D.val 위치 목록. cand: (len(target), 100) 코퍼스 위치."""
    S = Qemb[target] @ Qemb[support].T                         # (target, support)
    gold = {}                                                  # 코퍼스 위치 -> 지원 질문 열 번호
    for c, i in enumerate(support):
        for u in D.val[i]["reference_unit_ids"]:
            gold.setdefault(D.upos[u], []).append(c)
    gold = {k: np.array(v) for k, v in gold.items()}
    knn = np.argpartition(-S, KNN, axis=1)[:, :KNN]
    out = np.zeros((len(target), cand.shape[1], 3), np.float32)
    for r in range(len(target)):
        nb = set(knn[r].tolist())
        for k, u in enumerate(cand[r]):
            g = gold.get(u)
            if g is None:
                continue
            s = np.sort(S[r, g])[::-1]
            out[r, k] = (s[0], s[:3].mean(), sum(1 for c in g if c in nb) / KNN)
    return out


def features():
    D = s5.Data(); A = s12.attr_arrays(D)
    train_idx, dev_idx = s5.load_split(D)
    dev_qs = [D.val[i] for i in dev_idx]
    Q = np.load(OUT / "embeddings" / NB / "validation.npy"); Q = Q / np.linalg.norm(Q, axis=1, keepdims=True)
    tok = lambda idx: [D.t_val[i] for i in idx]
    Yt, Yr, riskvals = s11.labels(D, [D.val[i] for i in train_idx])
    Cd = s5.Components(D, train_idx, dev_qs, tok(dev_idx))
    Pt_d = s11.fit_predict(tok(train_idx), Yt, tok(dev_idx)); Pr_d = s11.fit_predict(tok(train_idx), Yr, tok(dev_idx))
    Xd, yd, cd, names = s12.build(D, Cd, dev_qs, s6.emb_cos("ft-C", "validation", dev_idx), Pt_d, Pr_d, riskvals, A)
    Nd = neighbor_feats(D, Q, list(train_idx), list(dev_idx), cd)
    order = list(train_idx); np.random.RandomState(1).shuffle(order)
    Xs, ys, Ns = [], [], []
    for f in range(5):
        tgt = order[f::5]; fit = [i for i in train_idx if i not in set(tgt)]
        tq = [D.val[i] for i in tgt]
        C = s5.Components(D, fit, tq, tok(tgt))
        Yt_f, Yr_f, _ = s11.labels(D, [D.val[i] for i in fit])
        P1 = s11.fit_predict(tok(fit), Yt_f, tok(tgt)); P2 = s11.fit_predict(tok(fit), Yr_f, tok(tgt))
        X, y, c, _ = s12.build(D, C, tq, s6.emb_cos("ft-C", "validation", tgt), P1, P2, riskvals, A)
        Xs.append(X); ys.append(y); Ns.append(neighbor_feats(D, Q, fit, tgt, c)); print(f"  조각 {f + 1}/5", flush=True)
    return D, dev_qs, np.concatenate(Xs), np.concatenate(ys), Xd, cd, np.concatenate(Ns), Nd


def main():
    D, dev_qs, Xt, yt, Xd, cd, Nt, Nd = features()
    print("dev 후보 100개 중 지원 질문에 정답으로 나온 적 있는 후보 비율:", f"{(Nd[:, :, 0] > 0).mean():.3f}", " 정답 후보 중:", f"{(Nd[:, :, 0][(Nt[:Nd.shape[0], :, 0] * 0 + 1) > 0] > 0).mean():.3f}")
    sets = [("기준 (특징 없음)", Xt, Xd), ("+ 이웃 특징 3개", np.concatenate([Xt, Nt], 2), np.concatenate([Xd, Nd], 2))]
    per = {}
    for name, X, Y in sets:
        qn, qr = [], []
        for sd in s32.SEEDS:
            m = s32.train(X, yt, {}, sd)
            sc = m.predict(Y.reshape(-1, Y.shape[2])).reshape(-1, Y.shape[1])
            r = s12.ndcg_orders(D, dev_qs, cd, sc); qn.append(r[0]); qr.append(r[1])
        per[name] = np.mean(qn, 0)
        print(f"{name:<18} N@3 {per[name].mean():.4f} (seed별 {', '.join(f'{a.mean():.4f}' for a in qn)})  R@3 {np.mean(qr, 0).mean():.4f}", flush=True)
    d = per[sets[1][0]] - per[sets[0][0]]; rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
    print(f"차이 {d.mean():+.4f}  [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]  좋아진 {(d > 0).sum()} 나빠진 {(d < 0).sum()}")


if __name__ == "__main__":
    main()
