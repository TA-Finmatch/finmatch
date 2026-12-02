"""20단계 (CPU): 질문 조건 충족 펀드 수와 부분 정답 지표.
조건 = step7 규칙 (위험등급, 상품유형, 만기 없음, 세제, 납입). 규칙 기반 근사이며 사람의 독립 판정이 아니다.
(1) 질문당 조건을 모두 만족하는 단위/펀드 수, 정답이 그 안에 들어가는 비율, 무작위로 3개 뽑을 때의 기대 Recall@3
(2) 부분 정답: 정답과 속성 (유형, 위험등급, 세제, 만기, 납입, 계좌) 이 모두 같은 단위도 인정 (가중 0.5 / 1.0) 한 Recall@3, NDCG@3
사용: python experiments/step20_condmatch.py dev | test11     (test11 은 최종 11단계 한 시스템만, 새 모델 선택 없음)
"""
import sys, json
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(ROOT / "evaluation"))
import step7_aux_eval as s7
import evaluation as ev

OUT = ROOT / "experiments" / "out"


def rj(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def attr_key(d):
    return (d["product_type"], d["risk_grade"], d["tax_type"], d["maturity_type"], d["payment_type"], d["account_type"])


def partial(top3, gold_ids, K, w):
    """정답 하나당 top-3 항목 하나를 일대일로 연결. 정확히 같으면 1, 속성이 같으면 w. 반환: (recall, ndcg)"""
    gold = [K.by_id[u] for u in gold_ids]
    gains = [0.0] * len(top3); used = set()
    for i, u in enumerate(top3):                       # 정확 일치 먼저
        if u in gold_ids and u not in used:
            gains[i] = 1.0; used.add(u)
    gk = [attr_key(K.by_id[u]) for u in gold_ids if u not in used]
    for i, u in enumerate(top3):
        if gains[i] == 0.0 and attr_key(K.by_id[u]) in gk:
            gk.remove(attr_key(K.by_id[u])); gains[i] = w
    rec = sum(gains) / len(gold_ids)
    dcg = sum(g / np.log2(i + 2) for i, g in enumerate(gains))
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(gold_ids), 3)))
    return rec, dcg / idcg


def count_stats(K, qs):
    rows = []
    fund = np.array([d["fund_id"] for d in K.rows])
    for q in qs:
        cons = s7.extract_constraints(q["question"])
        if not cons:
            rows.append(dict(qt=q["query_type"], has=False)); continue
        m = np.ones(len(K.rows), bool)
        for k, (v, _) in cons.items():
            m &= K.cons_mask(k, v)
        g = set(q["reference_unit_ids"]); gi = [K.rows.index(K.by_id[u]) for u in g] if False else [i for i, d in enumerate(K.rows) if d["unit_id"] in g]
        gm = int(m[gi].sum())
        n = int(m.sum())
        rows.append(dict(qt=q["query_type"], has=True, n=n, nf=len(set(fund[m])), gold_in=gm / len(g), allgold=gm == len(g), ncon=len(cons),
                         rand_r3=(min(3, n) * gm / len(g) / max(n, 1)) if n else 0.0))
    return rows


def main():
    mode = sys.argv[1]
    K = s7.Corpus()
    val = {q["question_id"]: q for q in rj(ROOT / "data/processed/v3/validation.jsonl")}
    if mode == "dev":
        dev = (ROOT / "experiments/splits/dev_ids.txt").read_text().split()
        qs = [val[i] for i in dev]
        files = {"기준선": "candidates_baseline_validation.jsonl", "10단계": "candidates_step6_dev.jsonl", "11단계": "candidates_step12_dev.jsonl"}
    else:
        qs = rj(ROOT / "data/processed/v3/test.jsonl")
        files = {"11단계": "candidates_step12_test.jsonl"}
    groups = ["전체", "고객특성 강조형", "투자성향 및 조건기반형", "상품 비교 추천형"]
    if mode == "dev":
        rows = count_stats(K, qs)
        print("== (1) 질문 조건을 모두 만족하는 단위 수 (조건이 뽑힌 질문만) ==")
        for g in groups:
            r = [x for x in rows if (g == "전체" or x["qt"] == g)]
            h = [x for x in r if x["has"]]
            n = np.array([x["n"] for x in h]); nf = np.array([x["nf"] for x in h])
            print(f"{g:14s} 조건 추출 {len(h)}/{len(r)}  단위 수 중앙값 {np.median(n):.0f} 평균 {n.mean():.0f} (펀드 중앙값 {np.median(nf):.0f})  ≤3개 {np.mean(n <= 3):.2f}  ≤10개 {np.mean(n <= 10):.2f}  ≤30개 {np.mean(n <= 30):.2f}  "
                  f"정답이 전부 조건 안 {np.mean([x['allgold'] for x in h]):.2f} (정답 평균 {np.mean([x['gold_in'] for x in h]):.2f})  무작위 3개 기대 R@3 {np.mean([x['rand_r3'] for x in h]):.3f}")
        from collections import Counter
        cls = Counter(attr_key(d) for d in K.rows)
        sz = {g: [] for g in groups}
        for q in qs:
            for u in q["reference_unit_ids"]:
                for g in ("전체", q["query_type"]):
                    sz[g].append(cls[attr_key(K.by_id[u])])
        print("\n== (1b) 정답과 속성 (유형·위험·세제·만기·납입·계좌) 이 같은 단위 수 (자기 포함) ==")
        for g in groups:
            a = np.array(sz[g]); print(f"{g:14s} 중앙값 {np.median(a):.0f} 평균 {a.mean():.0f}  ≤3 {np.mean(a <= 3):.2f}  ≤10 {np.mean(a <= 10):.2f}  ≤50 {np.mean(a <= 50):.2f}  ≤200 {np.mean(a <= 200):.2f}")
    print("\n== (2) 정확 vs 부분 정답 (질문 평균) ==")
    print(f"{'시스템':8s}{'유형':16s}{'R@3':>8}{'N@3':>8}{'부분R@3(0.5)':>14}{'부분N@3(0.5)':>14}{'부분R@3(1.0)':>14}{'부분N@3(1.0)':>14}")
    for sn, fn in files.items():
        cands = {r["question_id"]: r["unit_ids"] for r in rj(OUT / fn)}
        per = {g: defaultdict(list) for g in groups}
        for q in qs:
            top = cands[q["question_id"]][:3]; gold = set(q["reference_unit_ids"])
            vals = dict(r3=ev.recall_at_k(cands[q["question_id"]], gold, 3), n3=ev.ndcg_at_k(cands[q["question_id"]], gold, 3))
            for w, tag in ((0.5, "h"), (1.0, "f")):
                r, nn = partial(top, gold, K, w); vals["r" + tag] = r; vals["n" + tag] = nn
            for g in ("전체", q["query_type"]):
                for k, v in vals.items():
                    per[g][k].append(v)
        for g in groups:
            p = per[g]
            print(f"{sn:8s}{g:16s}{np.mean(p['r3']):8.3f}{np.mean(p['n3']):8.3f}{np.mean(p['rh']):14.3f}{np.mean(p['nh']):14.3f}{np.mean(p['rf']):14.3f}{np.mean(p['nf']):14.3f}")


if __name__ == "__main__":
    main()
