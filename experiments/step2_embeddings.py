"""2단계: 문장 임베딩 단독 검색.

모델 하나를 골라서 아래를 한 번에 한다.
  1. 입력 길이 한도 때문에 잘리는 문서·질문 비율을 먼저 재서 기록한다 (결과: embeddings/<모델>/truncation.json)
  2. 상품(corpus 의 search_text, TF-IDF 기준선과 같은 글)과 질문(question 원문)을 임베딩해서 .npy 로 저장한다.
     * 이미 저장된 파일은 다시 계산하지 않는다 (3단계 하이브리드에서도 이 파일을 읽어 쓴다). 다시 하려면 --overwrite.
  3. 코사인 유사도로 전체 corpus 3,930개 순위를 계산해서 top-100 후보를 순위·점수와 함께 저장한다
     (1단계와 같은 형식: candidates_<모델>_<split>.jsonl, top3_<모델>_<split>.jsonl)
  4. validation 점수 (전체 + 질문 유형 3개: R@3, NDCG@3, R@10, R@50, R@100) 를 출력하고
     experiment_log.csv 에 한 줄 넣는다 (같은 이름의 줄이 있으면 바꾼다).
     test 는 후보만 만들고 점수는 보지 않는다 (최종 비교 때 한 번).

실행 (저장소 루트에서, 작은 모델부터):
    python3 experiments/step2_embeddings.py ko-sroberta
    python3 experiments/step2_embeddings.py bge-m3
    python3 experiments/step2_embeddings.py kure-v1
    python3 experiments/step2_embeddings.py kure-v2
옵션: --max-len 512 (입력 한도, 기본 512)  --batch-size 16  --device cpu|mps  --splits validation test  --overwrite
      --limit 200 (질문을 앞에서 N개만 써서 빨리 시험. 이 경우 저장 이름 뒤에 _limit 가 붙고 실험표에는 안 넣는다)
모델 다운로드 없이 코드만 시험하려면 모델 이름에 `fake` 를 쓴다.
"""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
import evaluation as ev  # noqa: E402

DATA = ROOT / "data" / "processed" / "v3"
OUT = ROOT / "experiments" / "out"
EMB = OUT / "embeddings"

# ★ 모델 목록 (이름 → Hugging Face 이름). 작은 모델부터.
MODELS = {
    "ko-sroberta": "jhgan/ko-sroberta-multitask",
    "bge-m3": "BAAI/bge-m3",
    "kure-v1": "nlpai-lab/KURE-v1",
    "kure-v2": "nlpai-lab/KURE-v2",
    "fake": None,                       # 코드 시험용 (해시 임베딩, 다운로드 없음)
}
TOP_N = 100
KS = [3, 10, 50, 100]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ── 모델 ────────────────────────────────────────────────────
class FakeModel:
    """다운로드 없이 파이프라인을 시험하기 위한 가짜 모델: 낱말을 해시해서 256차원 자루에 담는다."""
    max_seq_length = 128

    def count_tokens(self, texts):
        return [len(t.split()) for t in texts]

    def encode(self, texts, batch_size=16, **_):
        out = np.zeros((len(texts), 256), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.split():
                out[i, hash(w) % 256] += 1.0
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def load_model(name, device, max_len):
    if name == "fake":
        m = FakeModel()
        m.max_seq_length = max_len
        return m, {"params": None, "dim": 256, "model_max_len": None}
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(MODELS[name], device=device)
    info = {"params": sum(p.numel() for p in m.parameters()),
            "dim": m.get_sentence_embedding_dimension(),
            "model_max_len": m.max_seq_length}
    m.max_seq_length = min(max_len, m.max_seq_length) if m.max_seq_length else max_len
    return m, info


def count_tokens(model, texts):
    if isinstance(model, FakeModel):
        return model.count_tokens(texts)
    tok = model.tokenizer
    return [len(x) for x in tok(texts, add_special_tokens=True, truncation=False)["input_ids"]]


def truncation_report(model, info, docs, queries, max_len):
    """문서·질문의 토큰 수 분포와, 여러 한도에서 잘리는 비율."""
    rep = {"model_info": info, "effective_max_len": model.max_seq_length}
    for key, texts in (("corpus", docs), ("question", queries)):
        n = np.array(count_tokens(model, texts))
        rep[key] = {"n": len(n), "mean": float(n.mean()), "median": float(np.median(n)), "p95": float(np.percentile(n, 95)),
                    "max": int(n.max()),
                    "truncated_at": {str(L): float((n > L).mean()) for L in (128, 256, 512, 1024, 8192)},
                    "truncated_at_effective": float((n > model.max_seq_length).mean())}
    return rep


# ── 평가 ────────────────────────────────────────────────────
def evaluate_split(qs, ids):
    acc = defaultdict(lambda: defaultdict(list))
    for q, top in zip(qs, ids):
        gold = set(q["reference_unit_ids"])
        for grp in ("전체", q["query_type"]):
            for k in KS:
                acc[grp][f"R@{k}"].append(ev.recall_at_k(top, gold, k))
            acc[grp]["NDCG@3"].append(ev.ndcg_at_k(top, gold, 3))
    return {g: {"n": len(d["R@3"]), **{k: sum(v) / len(v) for k, v in d.items()}} for g, d in acc.items()}


def update_log(name, label, res, note, changed="문장 임베딩 단독"):
    """experiment_log.csv 에서 같은 이름의 줄을 지우고 새 줄을 넣는다 (1단계가 만든 열을 그대로 쓴다)."""
    path = OUT / "experiment_log.csv"
    rows = []
    if path.exists():
        with open(path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
    types = sorted(t for t in res if t != "전체")
    header = ["실험 이름", "바꾼 것", "설정", "val R@3", "val NDCG@3", "val R@100"] + [f"R@3 {t}" for t in types] + ["유형별 R@100", "메모"]
    if rows and rows[0] != header:
        print(f"[알림] experiment_log.csv 의 열이 달라서 새 열로 덮어쓴다 (기존 {len(rows) - 1}줄은 유지 못 함)")
        rows = []
    if not rows:
        rows = [header]
    rows = [rows[0]] + [r for r in rows[1:] if r[0] != name]
    v = res
    rows.append([name, changed, label, f"{v['전체']['R@3']:.4f}", f"{v['전체']['NDCG@3']:.4f}", f"{v['전체']['R@100']:.4f}"]
                + [f"{v[t]['R@3']:.4f}" for t in types] + [" / ".join(f"{t} {v[t]['R@100']:.3f}" for t in types), note])
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows(rows)


# ── 본체 ────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=list(MODELS))
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--splits", nargs="+", default=["validation", "test"], choices=["validation", "test"])
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    name = a.model + ("_limit" if a.limit else "")
    emb_dir = EMB / name
    emb_dir.mkdir(parents=True, exist_ok=True)
    corpus = read_jsonl(DATA / "corpus.jsonl")
    unit_ids = [d["unit_id"] for d in corpus]
    docs = [d["search_text"] for d in corpus]
    splits = {s: read_jsonl(DATA / f"{s}.jsonl")[: a.limit] for s in a.splits}

    t0 = time.time()
    model, info = load_model(a.model, a.device, a.max_len)
    print(f"[{a.model}] 파라미터 {info['params']}, 차원 {info['dim']}, 모델 최대 입력 {info['model_max_len']} → 이번 입력 한도 {model.max_seq_length} 토큰")

    # 1. 잘리는 비율 (질문은 선택한 split 의 것)
    all_q = [q["question"] for qs in splits.values() for q in qs]
    rep = truncation_report(model, info, docs, all_q, a.max_len)
    (emb_dir / "truncation.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    c, qq = rep["corpus"], rep["question"]
    print(f"토큰 수: 상품 글 평균 {c['mean']:.0f} / 중앙값 {c['median']:.0f} / 최대 {c['max']}, 질문 평균 {qq['mean']:.0f} / 최대 {qq['max']}")
    print(f"입력 한도 {model.max_seq_length} 에서 잘리는 비율: 상품 글 {c['truncated_at_effective']:.1%}, 질문 {qq['truncated_at_effective']:.1%}")
    print("  (한도별 상품 글: " + ", ".join(f"{L}→{v:.0%}" for L, v in c["truncated_at"].items()) + ")")

    def embed(key, texts):
        path = emb_dir / f"{key}.npy"
        if path.exists() and not a.overwrite:
            print(f"  {key}: 저장된 파일 사용 ({path.name})")
            return np.load(path)
        t = time.time()
        X = np.asarray(model.encode(texts, batch_size=a.batch_size, normalize_embeddings=True,
                                    show_progress_bar=True, convert_to_numpy=True) if not isinstance(model, FakeModel)
                       else model.encode(texts), dtype=np.float32)
        np.save(path, X)
        print(f"  {key}: {X.shape} 저장 ({time.time() - t:.0f}초)")
        return X

    # 2. 임베딩 (한 번만 계산해서 저장)
    D = embed("corpus", docs)
    for split, qs in splits.items():
        Q = embed(split, [q["question"] for q in qs])

        # 3. 코사인 (정규화된 벡터의 내적) → 전체 순위 → top-100, 동점은 corpus 순서
        ids, scores = [], []
        for s in range(0, len(Q), 500):
            S = Q[s:s + 500] @ D.T
            order = np.argsort(-S, axis=1, kind="stable")[:, :TOP_N]
            ids.extend([[unit_ids[j] for j in row] for row in order])
            scores.extend([[round(float(S[i, j]), 6) for j in row] for i, row in enumerate(order)])
        qids = [q["question_id"] for q in qs]
        write_jsonl(OUT / f"candidates_{name}_{split}.jsonl",
                    [dict(question_id=x, unit_ids=y, scores=z) for x, y, z in zip(qids, ids, scores)])
        write_jsonl(OUT / f"top3_{name}_{split}.jsonl",
                    [dict(question_id=x, retrieved_unit_ids=y[:3]) for x, y in zip(qids, ids)])
        if split != "validation":
            continue

        # 4. validation 점수
        res = evaluate_split(qs, ids)
        chk = ev.evaluate(qs, {q["question_id"]: t[:3] for q, t in zip(qs, ids)}, k=3, corpus_ids=set(unit_ids))
        assert abs(chk["mean_recall"] - res["전체"]["R@3"]) < 1e-9
        (OUT / f"metrics_{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n== {name} validation ==")
        for g, r in sorted(res.items(), key=lambda kv: (kv[0] != "전체", kv[0])):
            print(f"  {g:<16} n={r['n']:<5} R@3 {r['R@3']:.4f}  NDCG@3 {r['NDCG@3']:.4f}  R@10 {r['R@10']:.4f}  R@50 {r['R@50']:.4f}  R@100 {r['R@100']:.4f}")
        if not a.limit:
            note = f"입력한도 {model.max_seq_length}, 상품 글 {c['truncated_at_effective']:.0%} 잘림"
            update_log(a.model, f"{MODELS[a.model]} (cosine, max_len={model.max_seq_length})", res, note)
            print("experiment_log.csv 에 한 줄 기록")
    print(f"\n끝 ({time.time() - t0:.0f}초). 다음: python3 experiments/step2_compare.py")


if __name__ == "__main__":
    main()
