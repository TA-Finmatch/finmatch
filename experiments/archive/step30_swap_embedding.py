"""30단계 (CPU, dev 전용): 1단계 임베딩을 바꿔 끼우고 전체 파이프라인 (step6 결합 → step12 LambdaMART) 을 다시 돌려 dev 에서 비교한다.

step12 의 'train' 방식 (dev 에서 고른 설정: leaves 7, 300 라운드) 을 그대로 쓴다.
  train 5,400개를 5조각으로 나눠 (확장·인기·분류기는 그 조각을 뺀 나머지로) 특징을 만들고 학습 → dev 1,000개 채점.
  임베딩만 --emb 이름 (out/embeddings/<이름>) 으로 바뀐다. 결합 가중치 δ=4, β=1 등 나머지는 ft-C 때와 같다 (바꾼 모델에 맞게 다시 고르지 않았다).
  test 는 쓰지 않는다. 임베딩 파일의 validation 행 중 train 행은 그 모델이 학습에 쓴 질문이라 train 특징이 실제보다 좋게 나오는 편향은 두 모델에 똑같이 있다.
출력: out/candidates_step30_<이름>_dev.jsonl (LambdaMART 정렬 결과, 질문별 상위 100) 과 out/step30_<이름>_dev.json (질문별 NDCG@3).
사용:  python experiments/archive/step30_swap_embedding.py --emb ft-C       # 대조군 (기존 step12 결과를 재현하는지 확인)
       python experiments/archive/step30_swap_embedding.py --emb ft-D1
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 최종 파이프라인 (experiments/)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import step5_expand as s5  # noqa: E402
import step6_embed_combine as s6  # noqa: E402
import step11_prior as s11  # noqa: E402
import step12_ltr as s12  # noqa: E402
from step2_embeddings import write_jsonl  # noqa: E402

OUT = s5.OUT
PARAMS = dict(num_leaves=7, learning_rate=0.05, min_data_in_leaf=50, feature_fraction=0.8, lambda_l2=10.0)
ROUNDS = 300


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--emb", required=True)
    a = ap.parse_args()
    D = s5.Data(); A = s12.attr_arrays(D)
    train_idx, dev_idx = s5.load_split(D)
    dev_qs = [D.val[i] for i in dev_idx]
    tok = lambda idx: [D.t_val[i] for i in idx]
    Yt, Yr, riskvals = s11.labels(D, [D.val[i] for i in train_idx])
    # dev 특징 (확장·인기·분류기는 train 5,400개로)
    Cd = s5.Components(D, train_idx, dev_qs, tok(dev_idx))
    Pt_d = s11.fit_predict(tok(train_idx), Yt, tok(dev_idx)); Pr_d = s11.fit_predict(tok(train_idx), Yr, tok(dev_idx))
    Xd, yd, cd, names = s12.build(D, Cd, dev_qs, s6.emb_cos(a.emb, "validation", dev_idx), Pt_d, Pr_d, riskvals, A)
    base = s12.ndcg_orders(D, dev_qs, cd, Xd[:, :, names.index("s0")])
    print(f"[{a.emb}] step6 결합 (LambdaMART 전): N@3 {base[0].mean():.4f} R@3 {base[1].mean():.4f} R@100 {base[2].mean():.3f}", flush=True)
    order = list(train_idx); np.random.RandomState(1).shuffle(order)
    folds = [order[i::5] for i in range(5)]
    Xs, ys = [], []
    for f, tgt in enumerate(folds):
        fit = [i for i in train_idx if i not in set(tgt)]
        tq = [D.val[i] for i in tgt]
        C = s5.Components(D, fit, tq, tok(tgt))
        Yt_f, Yr_f, _ = s11.labels(D, [D.val[i] for i in fit])
        P1 = s11.fit_predict(tok(fit), Yt_f, tok(tgt)); P2 = s11.fit_predict(tok(fit), Yr_f, tok(tgt))
        X, y, _, _ = s12.build(D, C, tq, s6.emb_cos(a.emb, "validation", tgt), P1, P2, riskvals, A)
        Xs.append(X); ys.append(y)
        print(f"  조각 {f + 1}/5 특징 완료", flush=True)
    m = s12.fit_lgb(np.concatenate(Xs), np.concatenate(ys), PARAMS, ROUNDS)
    sc = m.predict(Xd.reshape(-1, Xd.shape[2])).reshape(-1, Xd.shape[1])
    r = s12.ndcg_orders(D, dev_qs, cd, sc)
    print(f"[{a.emb}] LambdaMART (train 방식, leaves 7, {ROUNDS} 라운드): N@3 {r[0].mean():.4f} R@3 {r[1].mean():.4f} R@100 {r[2].mean():.3f}", flush=True)
    rows = []
    for q, c, s in zip(dev_qs, cd, sc):
        o = c[np.argsort(-s, kind="stable")]
        rows.append(dict(question_id=q["question_id"], unit_ids=[D.unit_ids[j] for j in o]))
    write_jsonl(OUT / f"candidates_step30_{a.emb}_dev.jsonl", rows)
    (OUT / f"step30_{a.emb}_dev.json").write_text(json.dumps(dict(
        emb=a.emb, step6=dict(ndcg3=base[0].tolist(), r3=base[1].tolist()),
        ltr=dict(ndcg3=r[0].tolist(), r3=r[1].tolist(), r100=r[2].tolist()), question_ids=[q["question_id"] for q in dev_qs]), ensure_ascii=False), encoding="utf-8")
    print(f"저장: candidates_step30_{a.emb}_dev.jsonl, step30_{a.emb}_dev.json")


if __name__ == "__main__":
    main()
