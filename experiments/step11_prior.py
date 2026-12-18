"""11단계: 질문 → (정답 상품들의 상품유형, 위험등급) 다중 레이블 분류기를 만들어 부드러운 사전확률로 점수에 더한다 (CPU).
  분류기: 레이블마다 로지스틱 회귀 (one-vs-rest), 특징 = 질문 TF-IDF (1~2-gram, Kiwi 토큰) [+ 임베딩].
  점수 = step6 최고 설정 점수 + γ_t · P(상품유형) + γ_r · P(위험등급)   (필터 아님)
  모든 가중치는 dev 로만 고른다. 사용: python experiments/step11_prior.py dev | final
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step5_expand as s5
import step6_embed_combine as s6

TYPES = s5.TYPES
RECIPE = dict(s6.BEST5, beta=1.0, delta={"ft-C": 4.0})


def labels(D, qs):
    risk = sorted({d["risk_grade"] for d in D.corpus})
    ty = np.zeros((len(qs), len(TYPES)), int); rk = np.zeros((len(qs), len(risk)), int)
    for i, q in enumerate(qs):
        for u in q["reference_unit_ids"]:
            d = D.corpus[D.upos[u]]
            ty[i, TYPES.index(d["product_type"])] = 1
            rk[i, risk.index(d["risk_grade"])] = 1
    return ty, rk, risk


def fit_predict(tok_fit, Yfit, tok_tgt, C=10.0):
    vec = TfidfVectorizer(analyzer=lambda x: x, ngram_range=(1, 1), sublinear_tf=True, min_df=2)
    # 1~2-gram: 토큰 리스트에서 직접 bigram 생성
    def ana(t):
        return t + [a + "_" + b for a, b in zip(t, t[1:])]
    vec = TfidfVectorizer(analyzer=ana, sublinear_tf=True, min_df=2)
    X = vec.fit_transform(tok_fit); Xt = vec.transform(tok_tgt)
    P = np.zeros((Xt.shape[0], Yfit.shape[1]))
    for k in range(Yfit.shape[1]):
        if Yfit[:, k].sum() == 0:
            continue
        P[:, k] = LogisticRegression(C=C, max_iter=2000).fit(X, Yfit[:, k]).predict_proba(Xt)[:, 1]
    return P


def prior_matrix(D, Pt, Pr, risk):
    ti = D.doc_type_idx
    ri = np.array([risk.index(d["risk_grade"]) for d in D.corpus])
    return Pt[:, ti].astype(np.float32), Pr[:, ri].astype(np.float32)


def main():
    cmd = sys.argv[1]
    D = s5.Data()
    train_idx, dev_idx = s5.load_split(D)
    if cmd == "dev":
        fit_idx, tgt_idx = train_idx, dev_idx
    else:
        fit_idx, tgt_idx = list(range(len(D.val))), None
    fit_q = [D.val[i] for i in fit_idx]
    Yt, Yr, risk = labels(D, fit_q)
    tgt_qs = [D.val[i] for i in dev_idx] if cmd == "dev" else D.test
    tgt_tok = [D.t_val[i] for i in dev_idx] if cmd == "dev" else D.t_test
    Pt = fit_predict([D.t_val[i] for i in fit_idx], Yt, tgt_tok)
    Pr = fit_predict([D.t_val[i] for i in fit_idx], Yr, tgt_tok)
    C = s5.Components(D, fit_idx, tgt_qs, tgt_tok)
    E = {"ft-C": s6.emb_cos("ft-C" if cmd == "dev" else "ft-final-C", "validation" if cmd == "dev" else "test", dev_idx if cmd == "dev" else None)}
    S0 = s6.score6(C, RECIPE, E)
    PT, PR = prior_matrix(D, Pt, Pr, risk)
    if cmd == "dev":
        Gt, Gr, _ = labels(D, tgt_qs)
        print("== 분류기 자체 성능 (dev 1,000개, train 5,400개로 학습) ==")
        for nm, P, G in (("상품유형", Pt, Gt), ("위험등급", Pr, Gr)):
            top = P.argmax(1)
            hit = G[np.arange(len(G)), top].mean()
            allk = (((P >= 0.5).astype(int)) == G).all(1).mean()
            maj = (G[:, G.sum(0).argmax()]).mean()
            print(f"  {nm}: 가장 높은 예측이 정답 집합에 들어감 {hit:.3f} (항상 최빈 클래스 {maj:.3f}), 0.5 기준 정확 일치 {allk:.3f}")
        res = {}
        for gt in (0, 0.5, 1, 2, 4):
            for gr in (0, 0.5, 1, 2, 4):
                for beta in (1.0, 0.0):
                    S = S0 - (1.0 - beta) * RECIPE["beta"] * C.types(True, 0.5) + gt * PT + gr * PR
                    _, _, per = s5.evaluate_scores(D, tgt_qs, S)
                    res[(gt, gr, beta)] = per
        base = res[(0, 0, 1.0)]["NDCG@3"]
        print(f"\n기준 (step6 최고 + 규칙 부스트): N@3 {base.mean():.4f}")
        for k, p in sorted(res.items(), key=lambda x: -x[1]["NDCG@3"].mean())[:8]:
            d = p["NDCG@3"] - base
            print(f"  γ_type={k[0]} γ_risk={k[1]} 규칙부스트={'유지' if k[2] else '제거'}  N@3 {p['NDCG@3'].mean():.4f} R@3 {p['R@3'].mean():.4f} R@100 {p['R@100'].mean():.3f}  기준 대비 {d.mean():+.4f} (쌍체 SE {d.std() / np.sqrt(len(d)):.4f})")
        bk = max(res, key=lambda k: res[k]["NDCG@3"].mean())
        json.dump(dict(gt=bk[0], gr=bk[1], beta=bk[2]), open(s5.OUT / "step11_chosen.json", "w"))
    else:
        ch = json.load(open(s5.OUT / "step11_chosen.json"))
        S = S0 - (1.0 - ch["beta"]) * RECIPE["beta"] * C.types(True, 0.5) + ch["gt"] * PT + ch["gr"] * PR
        for nm, SS in (("기준 (step6 최종)", S0), ("사전확률 추가", S)):
            res, _, _ = s5.evaluate_scores(D, D.test, SS)
            print(f"  {nm:<16}", s5.fmt(res))
        s5.subset_report(C, D, D.test, {"기준": S0, "사전확률 추가": S})


if __name__ == "__main__":
    main()
