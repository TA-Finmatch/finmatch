"""29단계 파일럿: Claude 판정으로 어려운 부정 예시의 거짓 부정 (정답 같은데 라벨이 없는 후보) 을 뺀다 (RocketQA 방식).

train 질문 일부 (기본 500개) 에서 step8 이 부정 예시로 뽑을 만한 후보 상위 --k 개 (기본 5) 를 골라
step28 판정기 (모델·프롬프트 선택) 로 적합/애매/부적합 을 매기고, step8 --denoise llm 이 읽는 파일로 내보낸다.
후보 고르는 순서는 step8 과 맞춘다: bge-m3-ft 임베딩 상위 40 과 기준선 TF-IDF 상위 30 을 번갈아, 정답 제외,
정답과 같은 product_type 을 우선. train 질문만 쓴다 (dev/test 는 코드에서 검사).

사용 (저장소 루트, 맥북 CPU):
  python experiments/step29_llm_negatives.py pool --n 500 --k 5          # → out/step28/pool_train500.csv (API 안 씀)
  python experiments/step28_llm_judge.py estimate --tag train500 --model sonnet --prompt v2
  python experiments/step28_llm_judge.py submit   --tag train500 --model sonnet --prompt v2
  python experiments/step28_llm_judge.py collect  --tag train500 --model sonnet --prompt v2 --wait
  python experiments/step29_llm_negatives.py export --tag train500 --suffix sonnet_v2   # → out/denoise_llm.jsonl
그 다음 GPU 서버에서: python -u experiments/step10_variants.py --variants D1,D4  (RUNPOD.md 29단계)
"""
import argparse, csv, json, random, sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
DATA, OUT, SPLITS = ROOT / "data" / "processed" / "v3", ROOT / "experiments" / "out", ROOT / "experiments" / "splits"


def rj(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def cmd_pool(a):
    import step28_llm_judge as j
    corpus = rj(DATA / "corpus.jsonl"); val = rj(DATA / "validation.jsonl")
    tr = set((SPLITS / "train_ids.txt").read_text().split()); dv = set((SPLITS / "dev_ids.txt").read_text().split())
    te = {q["question_id"] for q in rj(DATA / "test.jsonl")}
    assert tr.isdisjoint(dv) and tr.isdisjoint(te)
    by = {d["unit_id"]: d for d in corpus}
    train_q = [q for q in val if q["question_id"] in tr]
    qs = sorted(random.Random(a.seed).sample(train_q, a.n), key=lambda q: q["question_id"])
    # step8 mine_negatives 와 같은 방식: bge-m3-ft 임베딩 상위 40
    C = np.load(OUT / "embeddings" / "bge-m3-ft" / "corpus.npy"); Qall = np.load(OUT / "embeddings" / "bge-m3-ft" / "validation.npy")
    pos = {q["question_id"]: i for i, q in enumerate(val)}; uid = [d["unit_id"] for d in corpus]
    S = Qall[[pos[q["question_id"]] for q in qs]] @ C.T
    mined = {q["question_id"]: [uid[x] for x in row] for q, row in zip(qs, np.argsort(-S, axis=1)[:, :40])}
    base = {r["question_id"]: r["unit_ids"] for r in rj(OUT / "candidates_baseline_validation.jsonl")}
    rows, cover = [], []
    for q in qs:
        qid, gold = q["question_id"], set(q["reference_unit_ids"])
        m = [u for u in mined[qid] if u not in gold]; b = [u for u in base.get(qid, [])[:30] if u not in gold]
        inter = [u for pair in zip(m, b + [None] * len(m)) for u in pair if u] + b[len(m):]
        inter = list(dict.fromkeys(inter))
        gtypes = {by[g]["product_type"] for g in gold}
        same = [u for u in inter if by[u]["product_type"] in gtypes]
        pick = (same + [u for u in inter if u not in same])[:a.k]
        cover.append(len(pick) / max(1, len(same)))
        rm, rb = {u: i + 1 for i, u in enumerate(mined[qid])}, {u: i + 1 for i, u in enumerate(base.get(qid, [])[:30])}
        for u in pick:
            ct = j.render_candidate(by[u])
            rows.append(dict(question_id=qid, query_type=q.get("query_type", ""), unit_id=u, fund_name=by[u]["fund_name"],
                             rank_final=rm.get(u, ""), rank_base=rb.get(u, ""), custom_id=j.custom_id(qid, ct)))
    tag = f"train{a.n}"
    j.write_csv(j.pool_path(tag), rows, list(rows[0]))
    print(f"train 질문 {len(qs)}개 × 후보 {a.k}개 = {len(rows)}쌍 → {j.pool_path(tag).relative_to(ROOT)}")
    print(f"step8 이 부정 예시를 고르는 같은 유형 후보 중 판정되는 비율 (질문 평균): {np.mean(cover):.1%}")
    print(f"train 전체 5,400문항 중 {len(qs) / 5400:.1%} 만 정제된다 → 효과는 작게 나올 수 있다")


def cmd_export(a):
    p = OUT / "step28" / f"judgments_{a.tag}_{a.suffix}.csv"
    J = [r for r in csv.DictReader(open(p, encoding="utf-8-sig")) if r["label"]]
    with open(OUT / "denoise_llm.jsonl", "w", encoding="utf-8") as f:
        for r in J:
            f.write(json.dumps(dict(question_id=r["question_id"], unit_id=r["unit_id"], label=r["label"]), ensure_ascii=False) + "\n")
    c = Counter(r["label"] for r in J)
    print(f"{len(J)}쌍 → out/denoise_llm.jsonl  {dict(c)}  (step8 기본: '적합' {c['적합']}쌍을 부정 예시에서 뺀다)")


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("pool"); p.add_argument("--n", type=int, default=500); p.add_argument("--k", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p = sp.add_parser("export"); p.add_argument("--tag", default="train500"); p.add_argument("--suffix", default="sonnet_v2")
    a = ap.parse_args(); globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
