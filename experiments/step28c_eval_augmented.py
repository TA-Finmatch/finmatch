"""28c단계: 원래 라벨 지표와 보강 라벨 지표를 따로 계산한다. (API 안 씀)

같은 질문 집합 (판정된 질문만) 에서:
  원래 라벨  : R@3, Hit@3, NDCG@3 (reference_unit_ids 만 정답)         ← 기존 보고 수치와 같은 정의
  보강 라벨  : 정답 = 원래 라벨 ∪ LLM '적합' (--with-ambiguous 면 애매도)
     P@3    : 상위 3개 중 정답 비율 (정답 수가 늘어나도 분모가 3 이라 비교 가능)
     Hit@3  : 상위 3개 중 하나라도 정답
     NDCG@3 : 등급 이득 원래 라벨 2, 적합 1, 애매 0.5 (--with-ambiguous 일 때), 이상적 순위는 판정 풀 안에서
     R@3(원래 분모) : 상위 3개 중 정답 수 / 원래 라벨 수 (1 을 넘지 않게 자름) — '빠진 정답 때문에 깎인 정도' 참고용
  judged@3 : 상위 3개 중 판정된 (원래 라벨 또는 풀) 비율. 풀 밖 후보는 부적합으로 친다. 이 값이 1 보다 낮은
             시스템 (풀에 안 들어간 모델) 은 보강 지표가 불리하게 나온다.
사용:
  python experiments/step28c_eval_augmented.py --tag dev100 [--with-ambiguous]
      [--cands candidates_step12_dev.jsonl candidates_step6_dev.jsonl ...]   (기본: 풀에 쓴 두 파일)
출력: 화면 + out/step28/metrics_<tag>.csv
"""
import argparse, csv, json, math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "out"
DATA = ROOT / "data" / "processed" / "v3"


def rj(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def dcg(gains):
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="dev100"); ap.add_argument("--with-ambiguous", action="store_true")
    ap.add_argument("--cands", nargs="*")
    a = ap.parse_args()
    J = list(csv.DictReader(open(OUT / "step28" / f"judgments_{a.tag}.csv", encoding="utf-8-sig")))
    gain = {"적합": 1.0, "애매": 0.5 if a.with_ambiguous else 0.0, "부적합": 0.0}
    judged = defaultdict(dict)
    for r in J:
        judged[r["question_id"]][r["unit_id"]] = r["label"]
    missing = sum(1 for r in J if r["label"] not in gain)
    if missing:
        print(f"경고: 판정 안 된 쌍 {missing}개 (부적합으로 침). retry 후 다시 돌리세요.")
    Q = {q["question_id"]: q for f in ("validation.jsonl", "test.jsonl") for q in rj(DATA / f)}
    qids = sorted(judged)
    split = "test" if all(Q[q]["evaluation_role"] == "final_test" for q in qids) else "dev"
    cands = a.cands or ([f"candidates_step12_{split}.jsonl", f"candidates_step6_{split}.jsonl"])
    rows = []
    for cf in cands:
        P = {r["question_id"]: r["unit_ids"] for r in rj(OUT / cf)}
        qs = [q for q in qids if q in P]
        acc = defaultdict(float)
        for qid in qs:
            gold = set(Q[qid]["reference_unit_ids"]); jd = judged[qid]
            g = {u: 2.0 for u in gold}
            g.update({u: gain.get(l, 0.0) for u, l in jd.items() if u not in gold})
            rel = {u for u, v in g.items() if v > 0}
            top = P[qid][:3]
            hit_o = [u in gold for u in top]
            acc["orig_R@3"] += sum(hit_o) / len(gold)
            acc["orig_Hit@3"] += any(hit_o)
            acc["orig_NDCG@3"] += dcg([1.0 if h else 0 for h in hit_o]) / dcg([1.0] * min(3, len(gold)))
            hit_a = [u in rel for u in top]
            acc["aug_P@3"] += sum(hit_a) / 3
            acc["aug_Hit@3"] += any(hit_a)
            acc["aug_NDCG@3"] += dcg([g.get(u, 0.0) for u in top]) / dcg(sorted(g.values(), reverse=True)[:3])
            acc["aug_R@3_origdenom"] += min(1.0, sum(hit_a) / len(gold))
            acc["aug_n_relevant"] += len(rel)
            acc["judged@3"] += sum(u in gold or u in jd for u in top) / 3
        row = dict(cands=cf, n_questions=len(qs), **{k: round(v / len(qs), 4) for k, v in acc.items()})
        rows.append(row)
    keys = list(rows[0])
    print(f"tag={a.tag}  애매 포함={a.with_ambiguous}  질문 {len(qids)}개")
    for r in rows:
        print(f"\n{r['cands']} (n={r['n_questions']})")
        print("  원래 라벨 : " + "  ".join(f"{k[5:]} {r[k]:.4f}" for k in keys if k.startswith("orig_")))
        print("  보강 라벨 : " + "  ".join(f"{k[4:]} {r[k]:.4f}" for k in keys if k.startswith("aug_")))
        print(f"  judged@3 {r['judged@3']:.3f}")
    suffix = "_amb" if a.with_ambiguous else ""
    p = OUT / "step28" / f"metrics_{a.tag}{suffix}.csv"
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"\n저장 {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
