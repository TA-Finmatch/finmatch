"""35단계 (CPU): RAG 용 LambdaMART 를 새 임베딩 (ft-final-C2) 으로 다시 학습하고 파일로 저장한다.

방식은 12단계 final (cmd_final) 과 같다.
  validation 6,400개를 5조각으로 나눠, 조각마다 나머지 질문으로 확장·인기·분류기를 만들고 특징을 계산 → 합쳐서 학습.
  leaves 7, lr 0.05, min_data_in_leaf 50, feature_fraction 0.8, lambda_l2 10, 300 라운드 (12단계에서 dev 로 고른 값).
  1단계 결합 가중치 (δ=4, β=1) 도 그대로다. 임베딩만 ft-final-C → ft-final-C2 (모델 파일까지 저장된 것) 로 바뀐다.
test 는 쓰지도 채점하지도 않는다.

저장:
  experiments/out/models/ltr_<emb>.txt        LightGBM 모델
  experiments/out/models/ltr_<emb>_meta.json  특징 이름, 설정, 학습 질문 수
확인: 저장한 파일을 다시 불러와 학습 특징에 대한 예측이 메모리의 모델과 같은지 본다.

사용 (저장소 루트에서):  python experiments/step35_ltr_save.py [--emb ft-final-C2]
"""
import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np

try:                                    # 이 맥의 .venv lightgbm 은 libomp 를 못 찾아서 conda 것을 먼저 올린다
    ctypes.CDLL("/opt/miniconda3/lib/libomp.dylib", mode=ctypes.RTLD_GLOBAL)
except OSError:
    pass
import lightgbm as lgb  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step5_expand as s5  # noqa: E402
import step6_embed_combine as s6  # noqa: E402
import step11_prior as s11  # noqa: E402
import step12_ltr as s12  # noqa: E402

OUT = s5.OUT
PARAMS = dict(num_leaves=7, learning_rate=0.05, min_data_in_leaf=50, feature_fraction=0.8, lambda_l2=10.0)
ROUNDS = 300


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--emb", default="ft-final-C2")
    a = ap.parse_args()
    t0 = time.time()
    D = s5.Data(); A = s12.attr_arrays(D)
    allv = list(range(len(D.val)))
    tok = lambda idx: [D.t_val[i] for i in idx]
    _, _, riskvals = s11.labels(D, D.val)
    order = list(allv); np.random.RandomState(1).shuffle(order)
    folds = [order[i::5] for i in range(5)]
    Xs, ys, base = [], [], []
    for f, tgt in enumerate(folds):
        fit = [i for i in allv if i not in set(tgt)]
        tq = [D.val[i] for i in tgt]
        C = s5.Components(D, fit, tq, tok(tgt))
        Yt_f, Yr_f, _ = s11.labels(D, [D.val[i] for i in fit])
        P1 = s11.fit_predict(tok(fit), Yt_f, tok(tgt)); P2 = s11.fit_predict(tok(fit), Yr_f, tok(tgt))
        X, y, cand, names = s12.build(D, C, tq, s6.emb_cos(a.emb, "validation", tgt), P1, P2, riskvals, A)
        Xs.append(X); ys.append(y)
        print(f"  조각 {f + 1}/5 특징 완료 ({time.time() - t0:.0f}초)", flush=True)
    X, y = np.concatenate(Xs), np.concatenate(ys)
    m = s12.fit_lgb(X, y, PARAMS, ROUNDS)

    out_dir = OUT / "models"; out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"ltr_{a.emb}.txt"
    m.save_model(str(path))
    meta = dict(emb=a.emb, params=PARAMS, rounds=ROUNDS, recipe=s11.RECIPE, n_candidates=X.shape[1],
                features=names, n_train_questions=len(allv), n_rows=int(X.shape[0] * X.shape[1]),
                n_positive=int(y.sum()), fold_seed=1, created=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out_dir / f"ltr_{a.emb}_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # 확인: 저장한 모델을 다시 불러와 같은 예측이 나오는지
    flat = X.reshape(-1, X.shape[2])
    diff = np.abs(lgb.Booster(model_file=str(path)).predict(flat) - m.predict(flat)).max()
    print(f"\n저장: {path} ({path.stat().st_size / 1e3:.0f} KB), 특징 {len(names)}개, 학습 질문 {len(allv)}개 × 후보 {X.shape[1]}개, 정답 행 {int(y.sum())}개")
    print(f"다시 불러온 모델과 예측 최대 차이 {diff:.2e}")
    # 참고용: 학습에 쓴 질문 자체의 점수라 실제 성능보다 좋게 나온다 (성능 평가 아님)
    sc = m.predict(flat).reshape(X.shape[0], -1)
    qs = [D.val[i] for f in folds for i in f]
    def ndcg3(S):
        o = np.argsort(-S, 1, kind="stable")[:, :3]
        g = np.take_along_axis(y, o, 1)
        dcg = (g / np.log2(np.arange(2, 5))).sum(1)
        ideal = np.array([(1 / np.log2(np.arange(2, 2 + min(int(n), 3)))).sum() for n in [len(q["reference_unit_ids"]) for q in qs]])
        return (dcg / ideal).mean()
    s0 = X[:, :, names.index("s0")]
    print(f"[참고, 학습 질문 자체] NDCG@3 1단계 {ndcg3(s0):.4f} → LambdaMART {ndcg3(sc):.4f}  (총 {time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
