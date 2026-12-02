"""28b단계: LLM 판정 검증. 사람 판정용 200쌍 표본을 뽑고, 채운 뒤 Cohen's kappa 를 계산한다. (API 안 씀)

표본: judgments_<tag>.csv 에서 판정된 쌍을 LLM 라벨별로 층화 (기본: 적합·애매·부적합 고르게, 모자라면 남는 수를 다른 층에서).
      '적합' 이 실제로 라벨에 더해질 쌍이라 적합의 정밀도가 가장 중요해서 층화한다. --random 이면 단순 무작위.
      같은 질문에서 너무 많이 뽑히지 않게 질문당 최대 3쌍. 사람이 보는 파일에는 LLM 판정을 숨긴다 (blind).
      사람도 LLM 과 같은 정보 (질문 + 후보 글) 만 보게 기존 정답 목록은 넣지 않는다.
사용:
  python experiments/step28b_human_kappa.py sample --tag dev100 --n 200
      → out/step28/human_<tag>.csv   (human_label 칸을 적합/애매/부적합 으로 채우기, Excel 로 열어도 됨)
      → out/step28/human_<tag>_key.csv (LLM 판정, 채점용. 판정할 때 열지 말 것)
  python experiments/step28b_human_kappa.py kappa --tag dev100
      → 3분류 kappa (가중치 없음 / 선형 가중), 적합 vs 나머지 kappa, 혼동행렬, LLM 적합의 정밀도
"""
import argparse, csv, json, random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "out" / "step28"
DATA = ROOT / "data" / "processed" / "v3"
LABELS = ["적합", "애매", "부적합"]


def read_csv(p):
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(p, rows, fields):
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def cmd_sample(a):
    sys_path = str(Path(__file__).resolve().parent)
    import sys; sys.path.insert(0, sys_path)
    import step28_llm_judge as j
    J = [r for r in read_csv(OUT / f"judgments_{a.tag}.csv") if r["label"] in LABELS]
    # 쌍둥이 중복 (같은 custom_id) 은 하나만
    seen = set(); J = [r for r in J if not (r["custom_id"] in seen or seen.add(r["custom_id"]))]
    rng = random.Random(a.seed); rng.shuffle(J)
    per_q = Counter(); pick = []
    if a.random:
        quota = {None: a.n}
    else:
        by = defaultdict(list)
        for r in J:
            by[r["label"]].append(r)
        quota, left = {}, a.n
        for i, lab in enumerate(sorted(LABELS, key=lambda l: len(by[l]))):   # 작은 층부터
            q = min(len(by[lab]), left // (len(LABELS) - i)); quota[lab] = q; left -= q
    for r in J:
        key = None if a.random else r["label"]
        if quota.get(key, 0) > 0 and per_q[r["question_id"]] < 3:
            pick.append(r); quota[key] -= 1; per_q[r["question_id"]] += 1
    rng.shuffle(pick)
    C = j.load_corpus()
    Q = {q["question_id"]: q for f in ("validation.jsonl", "test.jsonl") for q in j.rj(DATA / f)}
    rows, key = [], []
    for i, r in enumerate(pick, 1):
        q = Q[r["question_id"]]
        rows.append(dict(item=i, question_id=r["question_id"], question=q["question"],
                         unit_id=r["unit_id"],
                         candidate=j.render_candidate(C[r["unit_id"]]), human_label="", human_note=""))
        key.append(dict(item=i, question_id=r["question_id"], unit_id=r["unit_id"], llm_label=r["label"],
                        llm_reason=r["reason"], rank_final=r["rank_final"], rank_base=r["rank_base"]))
    hp, kp = OUT / f"human_{a.tag}.csv", OUT / f"human_{a.tag}_key.csv"
    write_csv(hp, rows, list(rows[0])); write_csv(kp, key, list(key[0]))
    print(f"{len(rows)}쌍 (질문 {len(per_q)}개), LLM 라벨 분포 {dict(Counter(k['llm_label'] for k in key))}")
    print(f"사람 판정: {hp.relative_to(ROOT)} 의 human_label 칸에 적합/애매/부적합")
    print(f"채점 키 (열지 말 것): {kp.relative_to(ROOT)}")


def kappa(y1, y2, cats, weights=None):
    """Cohen's kappa. weights='linear' 이면 순서형 선형 가중."""
    k = len(cats); ix = {c: i for i, c in enumerate(cats)}; n = len(y1)
    O = [[0] * k for _ in range(k)]
    for a, b in zip(y1, y2):
        O[ix[a]][ix[b]] += 1
    r = [sum(O[i]) for i in range(k)]; c = [sum(O[i][j] for i in range(k)) for j in range(k)]
    W = [[(abs(i - j) / (k - 1) if weights == "linear" else float(i != j)) for j in range(k)] for i in range(k)]
    po = sum(W[i][j] * O[i][j] for i in range(k) for j in range(k)) / n
    pe = sum(W[i][j] * r[i] * c[j] for i in range(k) for j in range(k)) / n / n
    return 1 - po / pe if pe else float("nan"), O


def cmd_kappa(a):
    H = {r["item"]: r for r in read_csv(OUT / f"human_{a.tag}.csv")}
    K = {r["item"]: r for r in read_csv(OUT / f"human_{a.tag}_key.csv")}
    items = [i for i in K if H[i]["human_label"].strip() in LABELS]
    bad = [i for i in K if H[i]["human_label"].strip() and H[i]["human_label"].strip() not in LABELS]
    if bad:
        print(f"경고: 라벨이 적합/애매/부적합 이 아닌 항목 {bad[:10]}")
    hum = [H[i]["human_label"].strip() for i in items]; llm = [K[i]["llm_label"] for i in items]
    n = len(items)
    print(f"채운 쌍 {n}/{len(K)}")
    if n < 2:
        return
    k3, O = kappa(hum, llm, LABELS); k3w, _ = kappa(hum, llm, LABELS, "linear")
    kb, _ = kappa(["적합" if x == "적합" else "기타" for x in hum], ["적합" if x == "적합" else "기타" for x in llm], ["적합", "기타"])
    agree = sum(h == l for h, l in zip(hum, llm)) / n
    print(f"일치율 {agree:.3f}  kappa(3분류) {k3:.3f}  kappa(선형 가중) {k3w:.3f}  kappa(적합 vs 나머지) {kb:.3f}")
    print("\n혼동행렬 (행 = 사람, 열 = LLM)")
    print("        " + "".join(f"{c:>7}" for c in LABELS))
    for i, c in enumerate(LABELS):
        print(f"{c:>6}  " + "".join(f"{O[i][j]:>7}" for j in range(3)))
    tp = O[0][0]; pl = sum(O[i][0] for i in range(3)); ph = sum(O[0])
    print(f"\nLLM 적합의 정밀도 (사람도 적합) {tp / pl if pl else float('nan'):.3f} (n={pl}), "
          f"사람 적합 중 LLM 적합 {tp / ph if ph else float('nan'):.3f} (n={ph})")
    print(f"LLM 적합 중 사람 부적합 {O[2][0] / pl if pl else float('nan'):.3f}")
    res = dict(tag=a.tag, n=n, agreement=agree, kappa=k3, kappa_linear=k3w, kappa_binary=kb,
               confusion_rows_human_cols_llm=O, labels=LABELS)
    (OUT / f"kappa_{a.tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("※ 층화 표본이면 kappa 는 표본 분포 기준이다 (전체 판정 분포와 다름). 정밀도는 층 안에서 그대로 유효.")


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("sample"); p.add_argument("--tag", default="dev100"); p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--random", action="store_true")
    p = sp.add_parser("kappa"); p.add_argument("--tag", default="dev100")
    a = ap.parse_args(); globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
