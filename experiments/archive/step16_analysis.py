"""16단계 (CPU, dev 전용): 오류 분석.
 (1) dev R@3 로 다시 고르면 설정이 바뀌는지   (2) 실패 유형 분해   (3) 어려운 오답 점검표   (4) 상품 비교 추천형 오류 분석
후보: candidates_step12_dev.jsonl (train 5,400개만으로 만든 LambdaMART 결과, dev 질문은 학습에 쓰지 않았다)
사용: python experiments/archive/step16_analysis.py
"""
import csv, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation")); sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluation as ev
import step7_aux_eval as s7

DATA, OUT = ROOT / "data" / "processed" / "v3", ROOT / "experiments" / "out"
CMP = "상품 비교 추천형"


def rj(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


corpus = {d["unit_id"]: d for d in rj(DATA / "corpus.jsonl")}
val = {q["question_id"]: q for q in rj(DATA / "validation.jsonl")}
dev_ids = set((ROOT / "experiments/splits/dev_ids.txt").read_text(encoding="utf-8").split())
cands = {r["question_id"]: r["unit_ids"] for r in rj(OUT / "candidates_step12_dev.jsonl")}
qids = [q for q in cands if q in dev_ids]
assert len(qids) == 1000 and not (set(qids) & set((ROOT / "experiments/splits/train_ids.txt").read_text(encoding="utf-8").split()))


def line(*a):
    print(*a, flush=True)


# ── (1) R@3 vs NDCG@3 로 고르기 ──
line("== (1) 선택 기준을 dev R@3 로 바꾸면? ==")
for nm in ("bge-m3-ft", "ft-A", "ft-B", "ft-C"):
    p = OUT / f"finetune_{nm}_report.json"
    if p.exists():
        h = json.loads(p.read_text(encoding="utf-8"))["history"]
        hh = [x for x in h if x["epoch"] > 0]
        bn, br = max(hh, key=lambda x: x["NDCG@3"]), max(hh, key=lambda x: x["R@3"])
        line(f"  {nm}: 에폭별 (R@3/NDCG@3) " + ", ".join(f"{x['epoch']}: {x['R@3']:.4f}/{x['NDCG@3']:.4f}" for x in hh) + f" → NDCG 선택 에폭 {bn['epoch']}, R@3 선택 에폭 {br['epoch']}")
rows = list(csv.DictReader(open(OUT / "step6_dev_results.csv", encoding="utf-8-sig")))
tot = [r for r in rows if r["group"] == "전체"]
for r in tot:
    r["R3"], r["N3"] = float(r["R@3"]), float(r["NDCG@3"])
bn, br = max(tot, key=lambda r: r["N3"]), max(tot, key=lambda r: r["R3"])
line(f"  step6 dev 격자 ({len(tot)}개 설정, ft-C/ft-A/ft-B): NDCG@3 최고 = {bn['config']} (N@3 {bn['N3']:.4f}, R@3 {bn['R3']:.4f}) / R@3 최고 = {br['config']} (R@3 {br['R3']:.4f}, N@3 {br['N3']:.4f})")
top_r = sorted(tot, key=lambda r: -r["R3"])[:3]
line("    R@3 상위 3: " + "; ".join(f"{r['config']} R@3 {r['R3']:.4f}" for r in top_r))
line("  LTR (이전 출력에서 옮김, dev): 교차검증 (리프7,100) N .3555/R .3512, (7,300) .3559/.3515, (15,100) .3551/.3535, (15,300) .3502/.3488 → R@3 로 고르면 (15,100)")
line("                                 train→dev (7,100) .3465/.3442, (7,300) .3552/.3532, (15,100) .3465/.3472, (15,300) .3484/.3452 → 같은 (7,300)")
line("  cross-encoder 섞기 w (이전 출력, dev): NDCG 최고 w=0.6 (N .3213/R .3212), R@3 최고 w=0.4 (R .3213/N .3195)  → 차이 0.0001")

# ── (2) 실패 분해 ──
line("\n== (2) dev 실패 분해 (현재 최고: LambdaMART, train 5,400 만으로 학습) ==")
cat = {}
per = defaultdict(Counter)
for q in qids:
    g = set(val[q]["reference_unit_ids"]); c = cands[q]
    in100, in3 = g & set(c[:100]), g & set(c[:3])
    if not in100:
        k = "(a) 100개 안에 정답 없음"
    elif len(in3) == len(g) or len(in3) == min(len(g), 3):
        k = "(d) 적중 (정답 전부 상위 3)"
    elif in3:
        k = "(d') 일부만 상위 3"
    elif len(in100) == len(g):
        k = "(c) 정답 전부 100개 안, 상위 3은 하나도 못 맞춤"
    else:
        k = "(b) 정답 일부만 100개 안, 상위 3은 하나도 못 맞춤"
    cat[q] = k
    for t in ("전체", val[q]["query_type"]):
        per[t][k] += 1
order = ["(d) 적중 (정답 전부 상위 3)", "(d') 일부만 상위 3", "(c) 정답 전부 100개 안, 상위 3은 하나도 못 맞춤", "(b) 정답 일부만 100개 안, 상위 3은 하나도 못 맞춤", "(a) 100개 안에 정답 없음"]
types = ["전체"] + sorted(t for t in per if t != "전체")
line(f"  {'분류':<44}" + "".join(f"{t[:9]:>14}" for t in types))
for k in order:
    line(f"  {k:<44}" + "".join(f"{per[t][k]:>7} ({per[t][k] / sum(per[t].values()):>4.0%})" for t in types))
line("  n:" + "".join(f"{sum(per[t].values()):>14}" for t in types))
# 정답 수
line("  정답 수 분포 (dev): " + str(dict(Counter(len(val[q]["reference_unit_ids"]) for q in qids))))

# ── 공통: 문서 길이 (토큰 근사) ──
chars = np.array([len(d["search_text"]) for d in corpus.values()])
ratio = 411.0 / np.median(chars)                      # bge-m3 토큰 중앙값 411 (2단계 truncation.json) 로 글자→토큰 환산
cut_chars = 512 / ratio
line(f"\n  [참고] 코퍼스 글자 수 중앙값 {np.median(chars):.0f}, 토큰 환산 {ratio:.2f}토큰/글자, 512토큰 ≈ {cut_chars:.0f}자; 이 기준 512 초과 문서 {np.mean(chars > cut_chars):.1%} (2단계 실측: bge-m3 35.2%, KURE-v1 같은 계열)")

# ── (3) 어려운 오답 점검표 ──
rng = np.random.RandomState(0)
by_t = defaultdict(list)
for q in qids:
    by_t[val[q]["query_type"]].append(q)
pick = []
for t, n in ((CMP, 14), ("고객특성 강조형", 13), ("투자성향 및 조건기반형", 13)):
    pick += list(rng.choice(sorted(by_t[t]), n, replace=False))
HEAD = ["질문ID", "유형", "질문(앞 220자)", "구분", "순위", "상품명", "상품유형", "위험등급", "세제", "만기", "납입", "계좌", "정답과 같은 펀드", "질문 조건 중 위반", "추정판정(Claude, 규칙 기반 임시)", "사용자 판정(적절/부적절/애매)"]


def attrs(u):
    d = corpus[u]
    return [d["fund_name"], d["product_type"], d["risk_grade"], d["tax_type"], d["maturity_type"], d["payment_type"], d["account_type"]]


audit = []
judg = Counter()
for q in pick:
    Q = val[q]; g = list(Q["reference_unit_ids"]); gset = set(g)
    cons = s7.extract_constraints(Q["question"])
    gfund = {corpus[u]["fund_id"] for u in g}
    gtypes = {corpus[u]["product_type"] for u in g}
    for u in g:
        audit.append([q, Q["query_type"], Q["question"][:220], "정답", cands[q].index(u) + 1 if u in cands[q] else ">100"] + attrs(u) + ["", "", "", ""])
    nn = [u for u in cands[q][:30] if u not in gset][:5]
    for u in nn:
        d = corpus[u]
        viol = [s7.KIND_KO[k] for k, (v, _) in cons.items() if k != "type" and not s7.satisfies(k, v, d)]
        if "type" in cons and not s7.satisfies("type", cons["type"][0], d):
            viol.append("상품유형")
        same_fund = d["fund_id"] in gfund
        if same_fund:
            j = "적절 가능성 높음 (정답과 같은 펀드의 다른 계좌 단위)"
        elif not viol and d["product_type"] in gtypes:
            j = "적절 가능성 중간 (정답과 같은 유형, 질문 조건 위반 없음)"
        elif not viol:
            j = "애매 (조건 위반은 없으나 정답과 다른 유형)"
        else:
            j = "부적절 가능성 높음 (조건 위반: " + ",".join(viol) + ")"
        judg[j.split(" (")[0]] += 1
        audit.append([q, Q["query_type"], Q["question"][:220], "상위 오답", cands[q].index(u) + 1] + attrs(u) + ["O" if same_fund else "", ",".join(viol), j, ""])
with open(OUT / "step16_hn_audit.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(HEAD); w.writerows(audit)
line(f"\n== (3) 어려운 오답 점검표: dev 40문항 (비교 14, 고객특성 13, 투자성향 13), 질문마다 정답 + 상위 오답 5개 → step16_hn_audit.csv ==")
line("  내 임시 판정 (규칙 기반, 오답 " + str(sum(judg.values())) + "개): " + ", ".join(f"{k} {v} ({v / sum(judg.values()):.0%})" for k, v in judg.most_common()))

# ── (4) 상품 비교 추천형 오류 분석 ──
cmp_q = sorted(by_t[CMP])
sample = list(np.random.RandomState(1).choice(cmp_q, 50, replace=False))
names = {re.sub(r"\[.*?\]|\(.*?\)", "", d["fund_name"]).strip() for d in corpus.values() if len(d["fund_name"]) >= 6}
n_name = sum(any(n in val[q]["question"] for n in names) for q in cmp_q)
line(f"\n== (4) 상품 비교 추천형 dev {len(cmp_q)}문항 중 50문항 오류 분석 (무작위, seed 1) ==")
line(f"  [참고] 상품명이 질문에 직접 나오는 비교형 질문: {n_name}/{len(cmp_q)} → 이 데이터의 '비교'는 개별 상품이 아니라 상품 유형끼리 비교")
cnt, ex = Counter(), defaultdict(list)
trunc_fail = 0; trunc_hit = 0; nf = 0; nh = 0
for q in sample:
    Q = val[q]; g = set(Q["reference_unit_ids"]); top3 = cands[q][:3]
    gt = {corpus[u]["product_type"] for u in g}
    cons = s7.extract_constraints(Q["question"])
    cmp_types = set(cons["type"][0]) if "type" in cons else set()
    gtrunc = all(len(corpus[u]["search_text"]) > cut_chars for u in g)
    if g & set(top3):
        nh += 1; trunc_hit += gtrunc
        continue
    nf += 1; trunc_fail += gtrunc
    t3 = [corpus[u]["product_type"] for u in top3]
    wrong_side = sum(1 for t in t3 if cmp_types and t in cmp_types and t not in gt)
    other_type = sum(1 for t in t3 if t not in gt)
    viol_any = any(not s7.satisfies(k, v, corpus[u]) for u in top3 for k, (v, _) in cons.items() if k != "type")
    if wrong_side >= 2 or (other_type >= 2 and cmp_types):
        k = "(i) 비교한 두 유형 중 정답이 아닌 쪽을 추천"
    elif all(t in gt for t in t3) and not viol_any:
        k = "(iii) 정답과 같은 유형이고 조건도 맞는데 정답 목록에 없음 (그럴듯한 추천 누락)"
    else:
        k = "(iv) 기타 (유형은 맞췄으나 조건 위반 또는 혼합)"
    cnt[k] += 1
    if len(ex[k]) < 3:
        ex[k].append((q, Q["question"][-130:].replace("\n", " "), sorted(gt), t3, [corpus[u]["fund_name"][:24] for u in top3]))
line(f"  적중(정답이 상위 3에 하나라도) {nh}문항, 실패 {nf}문항")
for k, v in cnt.most_common():
    line(f"  {k}: {v}")
    for q, tail, gt, t3, nm in ex[k]:
        line(f"      예) {q} 정답유형 {gt} / 상위3 유형 {t3} {nm}\n          질문 끝: …{tail}")
line(f"  (ii) 정답 문서가 모두 512토큰(≈{cut_chars:.0f}자) 초과로 잘리는 비율: 실패 {trunc_fail}/{nf} ({trunc_fail / max(nf, 1):.0%}) vs 적중 {trunc_hit}/{nh} ({trunc_hit / max(nh, 1):.0%}) → 실패 쪽이 더 많이 잘리는지 비교")
head_ok = 0
