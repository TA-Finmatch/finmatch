"""진단 (3): 질문 유형별 실패 사례 (특히 '상품 비교 추천형').

화면 표
  - 유형별: 정답을 하나도 못 찾은 비율(top-3), 정답의 '최고 순위' 중앙값, top-100 안에 드는 비율
  - 유형(investment_type) 일치: top-3 에 정답과 같은 investment_type (주식형 / 채권형 …) 상품이 하나라도 있는가
    → 상품 비교 추천형은 '주식형 vs 채권형 중 뭐가 맞나' 를 묻고 정답이 그 유형의 상품이라,
      유형은 맞히는데 개별 상품에서 갈리는지, 유형부터 틀리는지 구분된다.
파일
  - diagnostics/out/failures_<질문유형>.md : 실패 질문 N 개 (질문 앞부분, 정답, 정답 순위, top-3 검색 결과)

실행 (저장소 루트에서):  python diagnostics/03_failures.py [모델이름: tfidf | tfidf-ngram]
"""
import random
import statistics
import sys
from collections import defaultdict

from common import MODELS, OUT, ev, get_ranked, load, refs

MODEL = sys.argv[1] if len(sys.argv) > 1 else "tfidf-ngram"   # ★ 기본: 가장 좋은 모델
N_SAMPLES = 20        # ★ 유형마다 뽑을 실패 사례 수
SEED = 0              # ★ 바꾸면 다른 사례가 뽑힌다
assert MODEL in MODELS

corpus, questions = load("validation")
cmap = {d["unit_id"]: d for d in corpus}
ranked = get_ranked(MODEL)

stats = defaultdict(lambda: defaultdict(list))
fails = defaultdict(list)
for q in questions:
    gold, top = refs(q), ranked[q["question_id"]]
    t = q["query_type"]
    ranks = [top.index(u) + 1 for u in gold if u in top]       # top-200 안 정답들의 순위
    best = min(ranks) if ranks else None
    rec3 = ev.recall_at_k(top, gold, 3)
    gold_types = {cmap[u]["investment_type"] for u in gold} - {None}      # investment_type 이 비어 있는 상품은 제외
    top3_types = {cmap[u]["investment_type"] for u in top[:3]} - {None}
    gold_funds = {cmap[u]["fund_id"] for u in gold}
    s = stats[t]
    s["zero3"].append(rec3 == 0)
    s["best_rank"].append(best if best else 10**6)             # 200위 밖은 매우 큰 값
    s["in100"].append(bool(best and best <= 100))
    s["type_ok"].append(bool(gold_types & top3_types))
    s["same_fund"].append(rec3 == 0 and bool(gold_funds & {cmap[u]["fund_id"] for u in top[:3]}))
    s["qlen"].append(len(q["question"]))
    if rec3 == 0:
        fails[t].append((q, gold, top, best))

print(f"모델: {MODEL}  (validation)\n")
print(f"{'질문 유형':<16}{'n':>6}{'top3 전멸':>10}{'최고순위 중앙값':>14}{'정답이 top100':>12}{'유형 일치':>10}{'같은펀드':>9}{'질문길이':>8}")
for t, s in sorted(stats.items()):
    n = len(s["zero3"])
    med = statistics.median(s["best_rank"])
    print(f"{t:<16}{n:>6}{sum(s['zero3'])/n:>10.1%}{(str(int(med)) if med < 10**6 else '>200'):>14}"
          f"{sum(s['in100'])/n:>12.1%}{sum(s['type_ok'])/n:>10.1%}{sum(s['same_fund'])/n:>9.1%}{statistics.mean(s['qlen']):>8.0f}")
print("\n최고순위 중앙값: 각 질문에서 정답 중 가장 높은 순위 (질문 절반이 이 순위 안에 정답이 있음)")
print("유형 일치: top-3 중 하나라도 정답과 같은 investment_type 인 질문 비율 | 같은펀드: top-3 전멸이지만 같은 fund_id 다른 단위가 있는 비율")

rng = random.Random(SEED)
for t, lst in fails.items():
    pick = rng.sample(lst, min(N_SAMPLES, len(lst)))
    path = OUT / f"failures_{MODEL}_{t.replace(' ', '_')}.md"
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# {t} 실패 사례 ({MODEL}, top-3 전멸 {len(lst)}개 중 {len(pick)}개 무작위)\n\n")
        for q, gold, top, best in pick:
            f.write(f"## {q['question_id']}\n\n**질문**: {q['question'][:600]}\n\n")
            f.write("**정답**\n")
            for u in sorted(gold):
                rk = top.index(u) + 1 if u in top else ">200"
                d = cmap[u]
                f.write(f"- (순위 {rk}) {u} {d['fund_name']} [{d['investment_type']}, 위험 {d['risk_grade']}등급, {d['account_type']}]\n")
            f.write("\n**top-3 검색 결과**\n")
            for u in top[:3]:
                d = cmap[u]
                f.write(f"- {u} {d['fund_name']} [{d['investment_type']}, 위험 {d['risk_grade']}등급, {d['account_type']}]\n")
            f.write("\n")
    print(f"저장: {path}")
