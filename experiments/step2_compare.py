"""2단계 비교: 기준선(TF-IDF N-gram) 과 임베딩 모델들을 한 표로 본다 (validation 만).

  - 모델별 전체 / 유형별 R@3, NDCG@3, R@100 과 기준선 대비 차이
  - 기준선과 임베딩이 top-3 에서 '맞힌 질문' 의 겹침
        맞힌 질문 = top-3 안에 정답이 하나라도 있는 질문 (Recall@3 > 0)
        겹침 비율 = (둘 다 맞힌 질문) / (기준선이 맞힌 질문),  Jaccard = 둘 다 / (둘 중 하나라도)
  - 모델끼리 (예: kure-v1 vs kure-v2) 도 같은 방식으로 비교
  - 합집합이 늘어나는 정도 = 하이브리드 (3단계) 로 얻을 수 있는 여지의 대략적인 크기

실행 (저장소 루트에서):  python3 experiments/step2_compare.py [모델이름 ...]   (이름을 안 주면 있는 것 전부)
출력: 화면 + experiments/out/step2_compare.json
"""
import json
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
import evaluation as ev  # noqa: E402

OUT = ROOT / "experiments" / "out"
BASE = "baseline"        # ★ 비교 기준 (1단계 실험 기준선)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


questions = read_jsonl(ROOT / "data" / "processed" / "v3" / "validation.jsonl")
names = sys.argv[1:] or sorted({p.name[len("candidates_"):-len("_validation.jsonl")]
                                for p in OUT.glob("candidates_*_validation.jsonl")
                                if "_limit" not in p.name and "fake" not in p.name})
if BASE not in names:
    names = [BASE] + names
names = [BASE] + [n for n in names if n != BASE]

# 질문별 점수
per = {}
for n in names:
    cand = {r["question_id"]: r["unit_ids"] for r in read_jsonl(OUT / f"candidates_{n}_validation.jsonl")}
    rows = []
    for q in questions:
        gold, top = set(q["reference_unit_ids"]), cand[q["question_id"]]
        rows.append(dict(type=q["query_type"], r3=ev.recall_at_k(top, gold, 3), ndcg3=ev.ndcg_at_k(top, gold, 3),
                         r100=ev.recall_at_k(top, gold, 100)))
    per[n] = rows

types = sorted({q["query_type"] for q in questions})
groups = ["전체"] + types


def mean(n, key, g):
    rs = [r[key] for r in per[n] if g == "전체" or r["type"] == g]
    return sum(rs) / len(rs)


print("== validation 점수 (괄호 안은 기준선 대비 차이) ==")
print(f"{'모델':<14}{'구분':<16}{'R@3':>16}{'NDCG@3':>16}{'R@100':>16}")
for n in names:
    for g in groups:
        cells = []
        for key in ("r3", "ndcg3", "r100"):
            v, b = mean(n, key, g), mean(BASE, key, g)
            cells.append(f"{v:.4f}" + ("" if n == BASE else f"({v - b:+.3f})"))
        print(f"{n:<14}{g:<16}" + "".join(f"{c:>16}" for c in cells))

# 맞힌 질문 겹침
hit = {n: [r["r3"] > 0 for r in per[n]] for n in names}


def overlap(a, b, mask=None):
    idx = [i for i in range(len(questions)) if mask is None or mask(i)]
    A = sum(hit[a][i] for i in idx)
    B = sum(hit[b][i] for i in idx)
    both = sum(hit[a][i] and hit[b][i] for i in idx)
    union = sum(hit[a][i] or hit[b][i] for i in idx)
    return dict(n=len(idx), a_hit=A, b_hit=B, both=both, only_a=A - both, only_b=B - both, union=union,
                share_of_a=both / A if A else float("nan"), jaccard=both / union if union else float("nan"))


print("\n== top-3 에서 정답을 하나라도 맞힌 질문의 겹침 (a=기준선 쪽, b=비교 모델) ==")
result = {}
pairs = [(BASE, n) for n in names[1:]] + [p for p in combinations(names[1:], 2)]
for a, b in pairs:
    o = overlap(a, b)
    result[f"{a}|{b}"] = o
    print(f"{a} vs {b}: a {o['a_hit']}개, b {o['b_hit']}개, 둘 다 {o['both']}개 | a 만 {o['only_a']}, b 만 {o['only_b']}"
          f" | a 가 맞힌 것 중 b 도 맞힘 {o['share_of_a']:.1%}, Jaccard {o['jaccard']:.3f}, 합집합 {o['union']}개 ({o['union'] / o['n']:.1%})")
    for t in types:
        ot = overlap(a, b, lambda i, t=t: questions[i]["query_type"] == t)
        print(f"    {t:<16} a {ot['a_hit']:>4}, b {ot['b_hit']:>4}, 둘 다 {ot['both']:>4}, 합집합 {ot['union']:>4} / {ot['n']}")

(OUT / "step2_compare.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\n저장: {OUT / 'step2_compare.json'}")
