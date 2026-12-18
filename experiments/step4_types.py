"""4단계 (1): 질문에서 상품유형(product_type) 추출.

규칙은 experiments/step4_type_map.json (v1) 에 있다. 이 파일은 그 규칙을 읽어서 쓰는 함수와,
추출이 얼마나 맞는지 재는 검사 명령을 담는다.

사용 (저장소 루트에서):
    python3 experiments/step4_types.py            # validation 에서 추출 정확도 측정 + 점검용 샘플 CSV
    python3 experiments/step4_types.py --samples 50 --seed 0

점검용 샘플: experiments/out/type_extraction_samples.csv
  (질문 id, 질문 유형, 마지막 문장, 추출된 유형과 가중치, 정답 유형).  '내가 보기엔 맞다/틀리다' 를 직접 표시해 보면 된다.
"""
import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAP_PATH = Path(__file__).resolve().parent / "step4_type_map.json"
DATA = ROOT / "data" / "processed" / "v3"
OUT = ROOT / "experiments" / "out"

TYPE_MAP = json.loads(MAP_PATH.read_text(encoding="utf-8"))
TYPES = TYPE_MAP["product_types"]


def last_sentence(question):
    parts = re.split(r"(?<=[.?!])\s+", question.strip())
    return parts[-1]


def extract(question, type_map=TYPE_MAP, outside=None, use_tiers=True, drop_rules=()):
    """질문에서 언급된 유형과 가중치. {product_type: 0~1}.

    - 규칙의 패턴이 질문에 나오면 target 유형에 tier 가중치 (high 1.0 / medium 0.6 / low 0.3, use_tiers=False 면 전부 1.0)
    - 마지막 문장에 나오면 그대로, 앞 문장에서만 나오면 outside 배를 곱한다 (기본 json 의 0.5)
    - 여러 규칙이 같은 유형을 가리키면 가장 큰 값
    """
    outside = type_map["outside_last_sentence_factor"] if outside is None else outside
    last = last_sentence(question)
    out = {}
    for rule in type_map["rules"]:
        if rule["name"] in drop_rules:
            continue
        in_last = any(p in last for p in rule["patterns"])
        in_any = in_last or any(p in question for p in rule["patterns"])
        if not in_any:
            continue
        factor = 1.0 if in_last else outside
        for t, tier in rule["targets"].items():
            w = (type_map["tiers"][tier] if use_tiers else 1.0) * factor
            if w > 0:
                out[t] = max(out.get(t, 0.0), w)
    return out


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    corpus = {d["unit_id"]: d for d in read_jsonl(DATA / "corpus.jsonl")}
    qs = read_jsonl(DATA / "validation.jsonl")

    print(f"규칙 {TYPE_MAP['version']} ({TYPE_MAP['date']}), 앞 문장에서만 언급되면 가중치 × {TYPE_MAP['outside_last_sentence_factor']}")
    for qt in sorted({q["query_type"] for q in qs}):
        sub = [q for q in qs if q["query_type"] == qt]
        cov = hit = n_e = 0
        for scope, outside in (("전체 문장 (앞 문장도 인정)", 0.5), ("마지막 문장만", 0.0)):
            cov = hit = n_e = 0
            per = defaultdict(lambda: [0, 0])
            for q in sub:
                E = extract(q["question"], outside=outside)
                G = {corpus[u]["product_type"] for u in q["reference_unit_ids"]}
                cov += bool(E); hit += G <= set(E); n_e += len(E)
                for t in E:
                    per[t][0] += 1; per[t][1] += t in G
            print(f"\n[{qt}] {scope}: 유형을 하나라도 추출 {cov / len(sub):.1%}, 정답 유형이 추출에 포함 {hit / len(sub):.1%}, 평균 추출 유형 수 {n_e / len(sub):.2f} (n={len(sub)})")
            print("   유형별 '추출됐을 때 정답 유형이었던 비율': " + ", ".join(f"{t} {per[t][1] / per[t][0]:.0%}({per[t][0]})" for t in TYPES if per[t][0]))

    # 점검용 샘플 (상품 비교 추천형)
    rng = random.Random(a.seed)
    cmp_qs = [q for q in qs if q["query_type"] == "상품 비교 추천형"]
    pick = rng.sample(cmp_qs, a.samples)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "type_extraction_samples.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["question_id", "마지막 문장", "추출(유형:가중치)", "정답 유형", "정답 유형이 추출에 포함", "직접 판정(맞음/틀림)"])
        for q in pick:
            E = extract(q["question"])
            G = sorted({corpus[u]["product_type"] for u in q["reference_unit_ids"]})
            w.writerow([q["question_id"], last_sentence(q["question"]), ", ".join(f"{t}:{v:.1f}" for t, v in sorted(E.items(), key=lambda kv: -kv[1])),
                        ", ".join(G), int(set(G) <= set(E)), ""])
    print(f"\n점검용 샘플 {a.samples}개 저장: {OUT / 'type_extraction_samples.csv'}")


if __name__ == "__main__":
    main()
