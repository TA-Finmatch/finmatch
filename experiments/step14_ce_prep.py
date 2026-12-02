"""14단계 준비 (CPU): LambdaMART 가 쓰는 후보 100개 목록을 저장한다 (cross-encoder 점수를 매길 대상).
  train 행 : step12 와 같은 5조각 (조각 밖 train 으로 만든 확장·분류기 + ft-C 임베딩)
  dev 행   : train 5,400개로 만든 확장 + ft-C
  test 행  : validation 6,400개로 만든 확장 + ft-final-C
→ experiments/out/ce_cands.jsonl  {question_id, split, unit_ids(100)}
"""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step5_expand as s5
import step6_embed_combine as s6
import step11_prior as s11


def main():
    D = s5.Data()
    train_idx, dev_idx = s5.load_split(D)
    tok = lambda idx: [D.t_val[i] for i in idx]
    rows = []

    def add(split, qs, C, Eq):
        S0 = s6.score6(C, s11.RECIPE, {"ft-C": Eq})
        for q, o in zip(qs, s5.top_ranked(S0, 100)):
            rows.append(dict(question_id=q["question_id"], split=split, unit_ids=[D.unit_ids[j] for j in o]))

    order = list(train_idx); np.random.RandomState(1).shuffle(order)
    for f, tgt in enumerate([order[i::5] for i in range(5)]):
        fit = [i for i in train_idx if i not in set(tgt)]
        tq = [D.val[i] for i in tgt]
        add("train", tq, s5.Components(D, fit, tq, tok(tgt)), s6.emb_cos("ft-C", "validation", tgt))
        print(f"train 조각 {f + 1}/5", flush=True)
    dq = [D.val[i] for i in dev_idx]
    add("dev", dq, s5.Components(D, train_idx, dq, tok(dev_idx)), s6.emb_cos("ft-C", "validation", dev_idx))
    allv = list(range(len(D.val)))
    add("test", D.test, s5.Components(D, allv, D.test, D.t_test), s6.emb_cos("ft-final-C", "test"))
    with open(s5.OUT / "ce_cands.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"저장: ce_cands.jsonl ({len(rows)}행: " + ", ".join(f"{s} {sum(r['split'] == s for r in rows)}" for s in ('train', 'dev', 'test')) + ")")


if __name__ == "__main__":
    main()
