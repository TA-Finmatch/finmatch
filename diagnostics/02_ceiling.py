"""진단 (2): search_text 가 똑같은 문서 그룹 때문에 생기는 '넘을 수 없는 상한'.

search_text 가 같은 문서들은 어떤 검색 모델도 구별할 수 없다 (점수가 항상 같다).
정답이 그런 그룹 안에 있으면 그만큼은 우연에 맡길 수밖에 없다.

계산 방식
  - 정답 하나가 '쌍둥이 그룹'(크기 2 이상) 안에 있으면 '구별 불가 정답'이다.
  - 상한(ceiling): 그룹 크기 s 안에 이 질문의 정답이 m 개이면, 그룹에서 문서 1칸을 쓸 때 기대 적중은 m/s.
    (m == s 이면 1.0 = 전부 정답이라 문제 없음.) 나머지 정답은 완벽히 찾는다고 가정하고
    k 칸을 기대 적중이 큰 순서로 채운 '기대 Recall@k 최댓값'을 계산한다.

실행 (저장소 루트에서):  python diagnostics/02_ceiling.py
출력: 화면 + diagnostics/out/ceiling_by_question.csv
"""
import csv
from collections import defaultdict

from common import OUT, load, refs

K = 3      # ★ 상한을 볼 k (validation 정답은 대부분 2개, test 는 3개)

for split in ["validation", "test"]:
    corpus, questions = load(split)

    # search_text → 같은 글을 가진 unit_id 들
    by_text = defaultdict(list)
    for d in corpus:
        by_text[d["search_text"]].append(d["unit_id"])
    group_of = {u: tuple(g) for g in by_text.values() for u in g}
    n_groups = sum(1 for g in by_text.values() if len(g) > 1)
    n_units = sum(len(g) for g in by_text.values() if len(g) > 1)

    n_gold = n_gold_twin = 0
    n_gold_ambiguous = 0          # 쌍둥이 중 일부만 정답 → 정말 구별 불가
    q_any_twin = q_any_ambig = 0
    ceil_sum = 0.0
    by_type = defaultdict(lambda: [0, 0.0, 0])   # n, ceiling 합, 구별불가 정답 있는 질문 수
    rows = []
    for q in questions:
        gold = refs(q)
        slots = []                                # 칸마다의 기대 적중 (큰 순으로 k 개 채움)
        seen_groups = set()
        ambiguous = twin = 0
        for u in gold:
            g = group_of[u]
            m = len(gold & set(g))
            if len(g) > 1:
                twin += 1
                if m < len(g):
                    ambiguous += 1
            if g in seen_groups:
                continue
            seen_groups.add(g)
            slots += [m / len(g)] * min(len(g), K)   # 그룹은 최대 len(g) 칸까지 쓸 수 있다
        slots = sorted(slots, reverse=True)[:K]
        ceiling = min(1.0, sum(slots) / len(gold))
        n_gold += len(gold)
        n_gold_twin += twin
        n_gold_ambiguous += ambiguous
        q_any_twin += twin > 0
        q_any_ambig += ambiguous > 0
        ceil_sum += ceiling
        t = by_type[q["query_type"]]
        t[0] += 1; t[1] += ceiling; t[2] += ambiguous > 0
        rows.append(dict(question_id=q["question_id"], query_type=q["query_type"], n_gold=len(gold),
                         gold_in_twin_group=twin, gold_ambiguous=ambiguous, ceiling_recall=round(ceiling, 4)))

    n = len(questions)
    print(f"\n===== {split} ({n} 질문) =====")
    print(f"corpus: search_text 가 같은 그룹 {n_groups}개 (문서 {n_units}개 / {len(corpus)}개)")
    print(f"정답 라벨 {n_gold}개 중 쌍둥이 그룹 안에 있는 것: {n_gold_twin} ({n_gold_twin / n_gold:.1%})")
    print(f"  └ 그중 '구별 불가'(그룹의 일부만 정답): {n_gold_ambiguous} ({n_gold_ambiguous / n_gold:.1%})")
    print(f"쌍둥이 정답이 하나라도 있는 질문: {q_any_twin} ({q_any_twin / n:.1%}),  구별 불가 정답 있는 질문: {q_any_ambig} ({q_any_ambig / n:.1%})")
    print(f"기대 Recall@{K} 상한 (평균): {ceil_sum / n:.4f}   ← 현재 TF-IDF 0.10~0.15 와 비교")
    for t, (cnt, cs, qa) in sorted(by_type.items()):
        print(f"  {t} (n={cnt}): 상한 {cs / cnt:.4f}, 구별 불가 정답 있는 질문 {qa / cnt:.1%}")
    with open(OUT / f"ceiling_by_question_{split}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

print(f"\n저장: {OUT}/ceiling_by_question_*.csv")
