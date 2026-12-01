"""진단 (1): TF-IDF Recall@K (K = 3, 10, 50, 100, 200).

읽는 법
  - Recall@100 이 높은데 Recall@3 이 낮다  → 정답이 후보 안에는 있다. '순위' 문제 (재순위화 · 하이브리드가 효과).
  - Recall@100 도 낮다                    → 정답이 아예 후보에 못 든다. '표현' 문제 (임베딩 · 질의 변환이 필요).

실행 (저장소 루트에서):  python diagnostics/01_recall_at_k.py
출력: 화면 표 + diagnostics/out/recall_at_k.csv
"""
import csv
from collections import defaultdict

from common import MODELS, OUT, ev, get_ranked, load, refs

KS = [3, 10, 50, 100, 200]          # ★ 보고 싶은 K 를 바꿔도 된다 (최대 MAX_RANK)

_, questions = load("validation")
rows = []
for model in MODELS:
    ranked = get_ranked(model)
    # 질문별로 K 마다 Recall 계산 → 전체 · 유형별 평균
    per_type = defaultdict(lambda: defaultdict(list))
    for q in questions:
        r, top = refs(q), ranked[q["question_id"]]
        for k in KS:
            rec = ev.recall_at_k(top, r, k)
            per_type["전체"][k].append(rec)
            per_type[q["query_type"]][k].append(rec)
            # 정답을 전부 찾았나 (all-hit) 도 같이 본다
            per_type["전체"][f"all{k}"].append(float(rec == 1.0))
            per_type[q["query_type"]][f"all{k}"].append(float(rec == 1.0))
    for t, d in per_type.items():
        n = len(d[KS[0]])
        rows.append(dict(model=model, query_type=t, n=n,
                         **{f"R@{k}": sum(d[k]) / n for k in KS},
                         **{f"all@{k}": sum(d[f'all{k}']) / n for k in KS}))

cols = ["model", "query_type", "n"] + [f"R@{k}" for k in KS] + [f"all@{k}" for k in KS]
print("Recall@K (validation) — all@K 는 정답을 전부 top-K 안에 넣은 질문의 비율\n")
print("  ".join(f"{c:<12}" if i < 2 else f"{c:>8}" for i, c in enumerate(cols)))
for r in sorted(rows, key=lambda r: (r["model"], r["query_type"] != "전체", r["query_type"])):
    print("  ".join(f"{r[c]:<12}" if i < 2 else (f"{r[c]:>8}" if i == 2 else f"{r[c]:>8.4f}")
                    for i, c in enumerate(cols)))

with open(OUT / "recall_at_k.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
print(f"\n저장: {OUT / 'recall_at_k.csv'}")
