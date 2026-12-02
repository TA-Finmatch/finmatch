"""34단계 (CPU, dev 전용): 질문유형을 특징으로 넣고, 상품 비교 추천형 전용 모델을 섞어 본다.

  (a) 기준: step30 과 같은 특징·설정
  (b) + 질문유형 (query_type, 3종 → 정수 번호 1개) 특징
  (c) 공통 모델 (b) + 비교형 전용 모델 (train 의 비교형 행만으로 학습) 을 비교형 질문에만 w=0.25/0.5 로 섞기
      (질문마다 점수를 평균 0·표준편차 1 로 맞춘 뒤 (1−w)·공통 + w·전용. 다른 유형은 공통 모델 그대로)
질문유형은 데이터의 정답 유형을 쓴다 (오라클). 실제 서비스에서는 입력 문장으로 판별해야 해서, TF-IDF 로지스틱 분류기의 dev 정확도도 같이 낸다.
seed 3개 평균, 기준과의 질문별 짝지은 부트스트랩 95% 구간. 전체와 유형별 NDCG@3 를 보고한다. test 는 쓰지 않는다.
사용:  python experiments/step34_query_type.py
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step5_expand as s5  # noqa: E402
import step12_ltr as s12  # noqa: E402
import step32_ltr_objective as s32  # noqa: E402

CMP = "상품 비교 추천형"


def boot(d, rng):
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
    return f"{d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]"


def main():
    D = s5.Data(); train_idx, dev_idx = s5.load_split(D)
    _, dev_qs, Xt, yt, Xd, cd = s32.features()
    # 특징 행 순서: dev 는 dev_idx 순서, train 은 step32.features 의 조각 순서 (order[f::5] 를 이어 붙임)
    order = list(train_idx); np.random.RandomState(1).shuffle(order)
    t_rows = [i for f in range(5) for i in order[f::5]]
    types = sorted({q["query_type"] for q in D.val}); tid = {t: k for k, t in enumerate(types)}
    qt_t = np.array([tid[D.val[i]["query_type"]] for i in t_rows]); qt_d = np.array([tid[q["query_type"]] for q in dev_qs])
    print("질문유형:", types, " dev 개수:", [int((qt_d == k).sum()) for k in range(len(types))])
    add = lambda X, qt: np.concatenate([X, np.repeat(qt[:, None, None], X.shape[1], 1).astype(float)], 2)
    cm_t, cm_d = qt_t == tid[CMP], qt_d == tid[CMP]
    import evaluation as ev

    def run(Xtr, ytr, Xte, extra=None):
        out = []
        for sd in s32.SEEDS:
            m = s32.train(Xtr, ytr, extra or {}, sd); out.append(m.predict(Xte.reshape(-1, Xte.shape[2])).reshape(-1, Xte.shape[1]))
        return out

    def per_q(scores):
        return np.mean([s12.ndcg_orders(D, dev_qs, cd, s)[0] for s in scores], 0)

    S_a = run(Xt, yt, Xd); Xt2, Xd2 = add(Xt, qt_t), add(Xd, qt_d); S_b = run(Xt2, yt, Xd2)
    S_cmp = run(Xt2[cm_t], yt[cm_t], Xd2)
    z = lambda s: (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)
    res = {"(a) 기준": per_q(S_a), "(b) + 질문유형 특징": per_q(S_b)}
    for w in (0.25, 0.5):
        mix = [np.where(cm_d[:, None], (1 - w) * z(b) + w * z(c), b) for b, c in zip(S_b, S_cmp)]
        res[f"(c) 비교형 전용 w={w}"] = per_q(mix)
    res["    비교형 전용만 (w=1, 참고)"] = per_q([np.where(cm_d[:, None], c, b) for b, c in zip(S_b, S_cmp)])
    rng = np.random.default_rng(0); base = res["(a) 기준"]
    print(f"{'설정':<28} {'전체 N@3':>8} {'비교형 N@3':>10} {'그 외':>7}   기준 대비 전체 차이 [95%]")
    for k, v in res.items():
        print(f"{k:<28} {v.mean():>8.4f} {v[cm_d].mean():>10.4f} {v[~cm_d].mean():>7.4f}   {boot(v - base, rng) if v is not base else '-'}   (비교형만: {boot((v - base)[cm_d], rng) if v is not base else '-'})")
    # 입력 문장으로 유형 판별 가능한지
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    txt = lambda ids: [D.val[i]["question"] for i in ids]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, sublinear_tf=True)
    clf = LogisticRegression(max_iter=300, C=5).fit(vec.fit_transform(txt(train_idx)), [tid[D.val[i]["query_type"]] for i in train_idx])
    acc = (clf.predict(vec.transform(txt(dev_idx))) == qt_d).mean()
    print(f"\n질문 문장만으로 유형 판별 (TF-IDF 로지스틱) dev 정확도 {acc:.3f}")


if __name__ == "__main__":
    main()
