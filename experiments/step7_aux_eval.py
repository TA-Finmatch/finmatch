"""보조 평가: (A) top-3 가 정답과 얼마나 비슷한가, (B) top-3 가 질문의 조건을 얼마나 만족하는가.

정확히 맞히지 못해도 '비슷한 상품' 을 가져오는지, 질문에 적힌 조건을 지키는지를 본다.
모든 조건 추출은 간단한 규칙 (정규식) 이라 근사치다. 규칙의 신뢰도는 '정답 상품이 그 조건을 만족하는 비율' 로 확인한다.

(A) 정답 유사도  (질문마다 top-3 와 정답 상품들을 비교, 평균은 질문 평균)
    - 정답 단위 적중 (참고): top-3 에 정답 단위가 하나라도 있는 질문 비율
    - 각 기준 (product_type / risk_grade / 둘 다 / fund_id) 에 대해
        '하나라도' = top-3 중 하나라도 정답 중 어떤 상품과 그 기준이 같은 질문 비율
        '항목당'   = top-3 항목 중 그 기준이 정답 중 어떤 상품과 같은 항목의 평균 비율
      fund_id 는 정답 단위가 아닌데 정답과 같은 펀드의 다른 단위 (연금 ↔ 일반 등)
    - 무작위 기대값: corpus 3,930개에서 한 개를 무작위로 뽑을 때 같은 기준에 맞을 확률 (항목당), 세 개를 뽑을 때 하나라도 맞을 확률 1-(1-p)^3
(B) 조건 충족  (질문 글에서 규칙으로 조건을 뽑고, 조건이 뽑힌 질문에서만 계산)
    위험등급 ("N등급", "N~M등급", "높은/보통/낮은 위험" 문구 → 허용 등급 집합), 상품유형 (step4_type_map 의 마지막 문장 규칙),
    만기 없음, 세제 혜택 (유/무), 납입 방식 (추가납입/일시납). 값: top-3 항목 중 조건을 만족하는 평균 비율.
    비교용: '정답' = 정답 상품의 만족 비율 (규칙이 얼마나 믿을 만한지의 상한), '무작위' = corpus 에서 무작위로 뽑았을 때의 만족 비율.
    '전체' 줄은 그 질문에서 뽑힌 조건을 모두 만족하는 비율.

사용 (저장소 루트에서):  python3 experiments/step7_aux_eval.py [--samples 30]
입력: experiments/out/ 의 candidates_baseline_*.jsonl, candidates_type_boost_*.jsonl (4단계), candidates_expansion_*.jsonl (5단계), candidates_step6_*.jsonl (6단계)
     (없는 시스템은 건너뛴다)
출력: 화면 표, experiments/out/step7_aux_results.csv, step7_constraint_samples.csv (규칙 점검용 샘플)
"""
import argparse
import csv
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from step4_types import extract, TYPES  # noqa: E402

DATA = ROOT / "data" / "processed" / "v3"
OUT = ROOT / "experiments" / "out"
SYSTEMS = ["baseline", "step4", "step5", "step6"]
FILES = {"test": {"baseline": "candidates_baseline_test.jsonl", "step4": "candidates_type_boost_test.jsonl",
                  "step5": "candidates_expansion_test.jsonl", "step6": "candidates_step6_test.jsonl"},
         "dev": {"baseline": "candidates_baseline_validation.jsonl", "step4": "candidates_type_boost_validation.jsonl",
                 "step5": "candidates_expansion_dev.jsonl", "step6": "candidates_step6_dev.jsonl"}}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ── 조건 추출 (규칙) ────────────────────────────────────────
RISK_WORDS = [(r"매우\s*높은\s*위험", 1), (r"다소\s*높은\s*위험", 3), (r"높은\s*위험", 2),
              (r"보통\s*위험", 4), (r"매우\s*낮은\s*위험", 6), (r"낮은\s*위험", 5)]     # 위험등급 1=매우 높은 … 6=매우 낮은
NO_MATURITY = r"만기(가|는|를|도|에|의)?\s*(따로\s*)?(없|제한이\s*없|제한\s*없|정해져\s*있지\s*않|정해지지\s*않|정하지\s*않|지정되지\s*않)"
TAX_YES = (r"세제\s*혜택(이|을|도|은|까지)?\s*(적용|제공|받|있|누릴|필요|원|관심|활용|고려|기대|선호|가능|중요|보고|중시)"
           r"|세제\s*혜택\s*(\w+\s*){0,3}(받|적용)")
TAX_NO = (r"세제\s*(혜택)?(이|은|도|를|가)?\s*(따로\s*)?(없|필요\s*없|원하지\s*않|무관|중요하지\s*않|적용되지\s*않|받지\s*않)"
          r"|세제\s*혜택(\s*\w+){0,2}\s*없이")
PAY_ADD = r"추가\s*납입(이|을|도|은)?\s*(가능|할\s*수|하고|원|선호|필요|허용|유연)|추가\s*납입\s*(가능|이\s*가능)"


def extract_constraints(text):
    """{조건: (값, 근거 글)}. 조건: risk (허용 등급 집합), type (마지막 문장의 유형 집합), maturity ('없음'), tax ('유'/'무'), pay."""
    c = {}
    s, spans = set(), []
    for m in re.finditer(r"(\d)\s*[~\-–]\s*(\d)\s*등급", text):
        a, b = int(m.group(1)), int(m.group(2))
        s |= set(range(min(a, b), max(a, b) + 1)); spans.append(m.group(0))
    for m in re.finditer(r"(?<![\d~\-])(\d)\s*등급", text):
        if 1 <= int(m.group(1)) <= 6:
            s.add(int(m.group(1))); spans.append(m.group(0))
    t = text
    for p, g in RISK_WORDS:
        m = re.search(p, t)
        if m:
            s.add(g); spans.append(m.group(0)); t = re.sub(p, " ", t)
    if s:
        c["risk"] = (frozenset(s), " / ".join(spans))
    ty = extract(text, outside=0.0, use_tiers=False)          # 마지막 문장에서 언급된 유형만
    if ty:
        c["type"] = (frozenset(ty), ", ".join(sorted(ty)))
    m = re.search(NO_MATURITY, text)
    if m:
        c["maturity"] = ("없음", m.group(0))
    m = re.search(TAX_NO, text)
    if m:
        c["tax"] = ("무", m.group(0))
    else:
        m = re.search(TAX_YES, text)
        if m:
            c["tax"] = ("유", m.group(0))
    m = re.search(r"일시\s*납", text)
    if m:
        c["pay"] = ("일시납", m.group(0))
    else:
        m = re.search(PAY_ADD, text)
        if m:
            c["pay"] = ("추가납입", m.group(0))
    return c


def satisfies(kind, val, d):
    if kind == "risk": return d["risk_grade"] in val
    if kind == "type": return d["product_type"] in val
    if kind == "maturity": return d["maturity_type"] == "만기 없음"
    if kind == "tax": return d["tax_type"] == val
    if kind == "pay": return d["payment_type"] == val


KINDS = ["risk", "type", "maturity", "tax", "pay"]
KIND_KO = {"risk": "위험등급", "type": "상품유형(마지막 문장)", "maturity": "만기 없음", "tax": "세제 혜택", "pay": "납입 방식"}


class Corpus:
    def __init__(self):
        self.rows = read_jsonl(DATA / "corpus.jsonl")
        self.by_id = {d["unit_id"]: d for d in self.rows}
        self.pt = np.array([d["product_type"] for d in self.rows])
        self.rg = np.array([d["risk_grade"] for d in self.rows])
        self.fund = np.array([d["fund_id"] for d in self.rows])
        self.uid = np.array([d["unit_id"] for d in self.rows])

    def cons_mask(self, kind, val):
        return np.array([satisfies(kind, val, d) for d in self.rows])


def mean(xs):
    xs = list(xs)
    return float(np.mean(xs)) if xs else float("nan")


def evaluate_system(K, qs, tops):
    """질문 목록과 {qid: top-3} → 질문별 기록 (A 와 B)."""
    recs = []
    for q in qs:
        top = [K.by_id[u] for u in tops[q["question_id"]][:3]]
        gold = [K.by_id[u] for u in q["reference_unit_ids"]]
        gu = {d["unit_id"] for d in gold}
        gpt, grg = {d["product_type"] for d in gold}, {d["risk_grade"] for d in gold}
        gpair, gfund = {(d["product_type"], d["risk_grade"]) for d in gold}, {d["fund_id"] for d in gold}
        item = {"unit": [d["unit_id"] in gu for d in top],
                "pt": [d["product_type"] in gpt for d in top], "rg": [d["risk_grade"] in grg for d in top],
                "both": [(d["product_type"], d["risk_grade"]) in gpair for d in top],
                "fund": [d["fund_id"] in gfund and d["unit_id"] not in gu for d in top]}
        # 무작위 기대값 (항목당 확률)
        p = {"unit": len(gu) / len(K.rows),
             "pt": np.isin(K.pt, list(gpt)).mean(), "rg": np.isin(K.rg, list(grg)).mean(),
             "both": np.mean([(a, b) in gpair for a, b in zip(K.pt, K.rg)]),
             "fund": (np.isin(K.fund, list(gfund)) & ~np.isin(K.uid, list(gu))).mean()}
        cons = extract_constraints(q["question"])
        B = {}
        for k, (val, _) in cons.items():
            mask = K.cons_mask(k, val)
            B[k] = dict(top=mean(satisfies(k, val, d) for d in top), gold=mean(satisfies(k, val, d) for d in gold), rand=float(mask.mean()))
        if cons:
            allm = np.ones(len(K.rows), dtype=bool)
            for k, (val, _) in cons.items():
                allm &= K.cons_mask(k, val)
            B["all"] = dict(top=mean(all(satisfies(k, v, d) for k, (v, _) in cons.items()) for d in top),
                            gold=mean(all(satisfies(k, v, d) for k, (v, _) in cons.items()) for d in gold), rand=float(allm.mean()))
        recs.append(dict(qt=q["query_type"], item=item, p=p, B=B))
    return recs


def summarize(recs_by_sys, groups):
    """표 한 벌을 돌려준다: A 와 B."""
    A, B = {}, {}
    for g in groups:
        sel = {s: [r for r in recs if g == "전체" or r["qt"] == g] for s, recs in recs_by_sys.items()}
        ref = next(iter(sel.values()))
        for key in ("unit", "pt", "rg", "both", "fund"):
            row = {"무작위 하나라도": mean(1 - (1 - r["p"][key]) ** 3 for r in ref), "무작위 항목당": mean(r["p"][key] for r in ref)}
            for s, rs in sel.items():
                row[f"{s} 하나라도"] = mean(any(r["item"][key]) for r in rs)
                row[f"{s} 항목당"] = mean(mean(r["item"][key]) for r in rs)
            A[(g, key)] = row
        for k in KINDS + ["all"]:
            has = {s: [r["B"][k] for r in rs if k in r["B"]] for s, rs in sel.items()}
            n = len(next(iter(has.values())))
            if n == 0:
                continue
            row = {"n": n, "정답": mean(b["gold"] for b in next(iter(has.values()))), "무작위": mean(b["rand"] for b in next(iter(has.values())))}
            for s in sel:
                row[s] = mean(b["top"] for b in has[s])
            B[(g, k)] = row
    return A, B


def print_tables(split, A, B, groups, systems):
    names = {"unit": "정답 단위 (참고)", "pt": "상품유형", "rg": "위험등급", "both": "상품유형+위험등급", "fund": "같은 펀드 다른 단위"}
    for g in groups:
        print(f"\n===== {split} · {g} · (A) 정답과의 유사도: 하나라도 / 항목당 =====")
        print(f"{'기준':<18}{'무작위':>14}" + "".join(f"{s:>14}" for s in systems))
        for key in names:
            r = A[(g, key)]
            print(f"{names[key]:<18}{r['무작위 하나라도']:>7.3f}/{r['무작위 항목당']:.3f}" + "".join(f"{r[s + ' 하나라도']:>7.3f}/{r[s + ' 항목당']:.3f}" for s in systems))
        print(f"----- {split} · {g} · (B) 조건 충족률 (조건이 뽑힌 질문만, top-3 항목 평균) -----")
        print(f"{'조건':<20}{'뽑힌 질문':>8}{'정답':>8}{'무작위':>8}" + "".join(f"{s:>9}" for s in systems))
        for k in KINDS + ["all"]:
            if (g, k) in B:
                r = B[(g, k)]
                print(f"{KIND_KO.get(k, '조건 전부'):<20}{r['n']:>8}{r['정답']:>8.3f}{r['무작위']:>8.3f}" + "".join(f"{r[s]:>9.3f}" for s in systems))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=int, default=30)
    a = ap.parse_args()
    K = Corpus()
    val = read_jsonl(DATA / "validation.jsonl")
    test = read_jsonl(DATA / "test.jsonl")
    dev_ids = set((ROOT / "experiments" / "splits" / "dev_ids.txt").read_text(encoding="utf-8").split())
    sets = {"test": test, "dev": [q for q in val if q["question_id"] in dev_ids]}
    groups = ["전체", "고객특성 강조형", "투자성향 및 조건기반형", "상품 비교 추천형"]
    rows_csv = []

    # ── 규칙 점검: 검증 질문 전체에서 추출률과 '정답이 조건을 만족하는 비율' ──
    print("== 조건 추출 규칙 점검 (validation 6,400개) ==")
    print(f"{'조건':<22}{'추출률':>8}{'정답 만족':>10}{'corpus 만족':>12}")
    cov = defaultdict(lambda: [0, 0, 0])
    for q in val:
        for k, (v, _) in extract_constraints(q["question"]).items():
            cov[k][0] += 1
            for u in q["reference_unit_ids"]:
                cov[k][1] += 1
                cov[k][2] += satisfies(k, v, K.by_id[u])
    corp_share = {"maturity": K.cons_mask("maturity", "없음").mean(), "tax": K.cons_mask("tax", "유").mean(),
                  "pay": K.cons_mask("pay", "추가납입").mean()}
    for k in KINDS:
        n, gt, gs = cov[k]
        corp_txt = format(corp_share[k], ".1%") if k in corp_share else "-"
        print(f"{KIND_KO[k]:<22}{n / len(val):>8.1%}{gs / max(gt, 1):>10.1%}{corp_txt:>12}")
    for q_type in groups[1:]:
        sub = [q for q in val if q["query_type"] == q_type]
        print(f"  [{q_type}] 추출률: " + ", ".join(f"{KIND_KO[k]} {np.mean([k in extract_constraints(q['question']) for q in sub]):.0%}" for k in KINDS))
    print("  (위험등급 1=매우 높음 … 6=매우 낮음. 규칙: 질문의 'N등급', 'N~M등급', '높은/보통/낮은 위험' 문구를 허용 등급으로. 과거 투자경험 등급도 섞일 수 있어 근사치)")

    # 규칙 샘플 (점검용)
    rng = random.Random(0)
    with open(OUT / "step7_constraint_samples.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["question_id", "추출된 조건 (근거)", "정답 상품 속성", "직접 판정"])
        for q in rng.sample(val, a.samples):
            c = extract_constraints(q["question"])
            gold = [K.by_id[u] for u in q["reference_unit_ids"]]
            w.writerow([q["question_id"], " | ".join(f"{KIND_KO[k]}={sorted(v) if isinstance(v, frozenset) else v} ('{s}')" for k, (v, s) in c.items()),
                        " | ".join(f"{d['product_type']}/{d['risk_grade']}등급/{d['maturity_type'][:6]}/세제{d['tax_type']}/{d['payment_type']}" for d in gold), ""])
    print(f"점검용 샘플 {a.samples}개: {OUT / 'step7_constraint_samples.csv'}")

    # ── 시스템별 평가 ──
    for split, qs in sets.items():
        ids = {q["question_id"] for q in qs}
        recs_by_sys = {}
        for s in SYSTEMS:
            path = OUT / FILES[split][s]
            if not path.exists():
                print(f"[건너뜀] {split} {s}: {path.name} 없음")
                continue
            tops = {r["question_id"]: r["unit_ids"][:3] for r in read_jsonl(path) if r["question_id"] in ids}
            recs_by_sys[s] = evaluate_system(K, qs, tops)
        systems = list(recs_by_sys)
        A, B = summarize(recs_by_sys, groups)
        print_tables(split, A, B, groups, systems)
        for (g, key), row in A.items():
            for col, v in row.items():
                rows_csv.append([split, "A", g, key, col, v])
        for (g, k), row in B.items():
            for col, v in row.items():
                rows_csv.append([split, "B", g, k, col, v])
    with open(OUT / "step7_aux_results.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["split", "part", "group", "item", "column", "value"]); w.writerows(rows_csv)
    print(f"\n저장: {OUT / 'step7_aux_results.csv'}")


if __name__ == "__main__":
    main()
