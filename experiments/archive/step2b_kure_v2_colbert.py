"""2b단계 (CPU, dev 전용): nlpai-lab/KURE-v2 기본 모델 (미세조정 없음) 단독 검색.

KURE-v2 는 bge-m3/KURE-v1 같은 단일 벡터 모델이 아니라 ColBERT (late interaction) 모델이다
(토큰마다 128차원 벡터, 질문-문서 점수 = MaxSim). 그래서 step2_embeddings.py (SentenceTransformer, 코사인) 로는
제대로 못 돌린다 (예전 kure-v2/truncation.json 은 Dense 층 없이 백본만 읽은 결과). 이 스크립트는 pylate 로 읽는다.
  * 문서: corpus 의 search_text 3,930개, 입력 한도 512 토큰 (step2 의 max_len 512 와 같게)
  * 질문: dev 1,000개 (experiments/splits/dev_ids.txt). 질문 입력 한도 두 가지
        q64  = 모델 기본 (query_length 64, 모자란 칸은 <mask> 로 채움 = 질문 확장)
        q512 = 512 (질문이 잘리지 않게, step2 와 같은 한도)
  * 점수: MaxSim (모델 본래 방식) — 3,930개 전체에 대해 계산
  * 참고용: 토큰 벡터 평균을 정규화한 단일 벡터의 코사인 (step2 와 같은 '코사인' 규칙, 모델이 의도한 쓰임은 아님)
test.jsonl 은 열지 않는다. 지표는 evaluation.py 의 recall_at_k / ndcg_at_k (k=3,5,10,20) 와 R@100.
출력: out/embeddings/kure-v2-colbert/ (문서·질문 토큰 벡터, truncation.json), out/step2b_kure_v2_dev.json,
      out/candidates_step2b_kure-v2-<변형>_dev.jsonl
실행: pylate 가 python 3.10+ 를 요구해서 저장소 .venv (3.9) 가 아닌 별도 가상환경에서 돌렸다.
    uv venv -p python3.12 venv_pylate && VIRTUAL_ENV=venv_pylate uv pip install pylate
    venv_pylate/bin/python experiments/archive/step2b_kure_v2_colbert.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation"))
import evaluation as ev  # noqa: E402

DATA = ROOT / "data" / "processed" / "v3"
OUT = ROOT / "experiments" / "out"
EMB = OUT / "embeddings" / "kure-v2-colbert"
KS = (3, 5, 10, 20)
DOC_LEN = 512


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def metrics(qs, ranked):
    acc = {f"R@{k}": [] for k in KS} | {f"NDCG@{k}": [] for k in KS} | {"R@100": []}
    for q, top in zip(qs, ranked):
        g = set(q["reference_unit_ids"])
        for k in KS:
            acc[f"R@{k}"].append(ev.recall_at_k(top, g, k)); acc[f"NDCG@{k}"].append(ev.ndcg_at_k(top, g, k))
        acc["R@100"].append(ev.recall_at_k(top, g, 100))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def maxsim_scores(Q, docs, q_batch=8, tok_chunk=60000):
    """Q: (nq, Lq, 128) 질문 토큰 벡터 (확장 토큰 포함), docs: 문서별 (Ld_i, 128). 반환 (nq, ndocs) MaxSim 합."""
    T = torch.from_numpy(np.concatenate(docs).astype(np.float32))
    owner = torch.from_numpy(np.repeat(np.arange(len(docs)), [len(d) for d in docs]))
    nd = len(docs)
    out = np.zeros((len(Q), nd), np.float32)
    Qt = torch.from_numpy(Q.astype(np.float32))
    for s in range(0, len(Q), q_batch):
        qb = Qt[s:s + q_batch]                                    # (b, Lq, 128)
        b, Lq, _ = qb.shape
        best = torch.full((b * Lq, nd), -1e9)
        flat = qb.reshape(b * Lq, -1)
        for c in range(0, len(T), tok_chunk):
            sim = flat @ T[c:c + tok_chunk].T                     # (b*Lq, chunk)
            idx = owner[c:c + tok_chunk].expand(b * Lq, -1)
            best.scatter_reduce_(1, idx, sim, reduce="amax", include_self=True)
        out[s:s + b] = best.reshape(b, Lq, nd).sum(1).numpy()
    return out


def main():
    from pylate import models
    torch.set_num_threads(max(1, torch.get_num_threads()))
    corpus = read_jsonl(DATA / "corpus.jsonl")
    unit_ids = [d["unit_id"] for d in corpus]
    docs = [d["search_text"] for d in corpus]
    dev_ids = set((ROOT / "experiments" / "splits" / "dev_ids.txt").read_text(encoding="utf-8").split())
    dev = [q for q in read_jsonl(DATA / "validation.jsonl") if q["question_id"] in dev_ids]
    assert len(dev) == 1000
    EMB.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 잘림 비율 (토크나이저 기준, 특수 토큰 포함. pylate 는 [D]/[Q] 접두 토큰을 1개 더 넣는다)
    m0 = models.ColBERT("nlpai-lab/KURE-v2", document_length=DOC_LEN, device="cpu").float()   # 가중치가 bf16 으로 읽혀 CPU 에서 매우 느리다 → fp32
    tok = m0.tokenizer
    n_doc = np.array([len(x) + 1 for x in tok(docs, add_special_tokens=True, truncation=False)["input_ids"]])
    n_q = np.array([len(x) + 1 for x in tok([q["question"] for q in dev], add_special_tokens=True, truncation=False)["input_ids"]])
    trunc = {"corpus": {"mean": float(n_doc.mean()), "median": float(np.median(n_doc)), "max": int(n_doc.max()),
                        "truncated_at": {str(L): float((n_doc > L).mean()) for L in (128, 256, 512, 1024, 8192)}},
             "question_dev": {"mean": float(n_q.mean()), "max": int(n_q.max()),
                              "truncated_at": {str(L): float((n_q > L).mean()) for L in (64, 128, 256, 512)}}}
    (EMB / "truncation.json").write_text(json.dumps(trunc, ensure_ascii=False, indent=2), encoding="utf-8")
    print("잘림:", json.dumps(trunc, ensure_ascii=False), flush=True)

    dpath = EMB / "corpus_tokens.npz"
    if dpath.exists():
        z = np.load(dpath); flat, lens = z["flat"], z["lens"]
        D = np.split(flat, np.cumsum(lens)[:-1])
    else:
        D = m0.encode(docs, batch_size=16, is_query=False, show_progress_bar=True)
        D = [np.asarray(d, dtype=np.float16) for d in D]
        np.savez(dpath, flat=np.concatenate(D), lens=np.array([len(d) for d in D]))
    D = [d.astype(np.float32) for d in D]
    print(f"문서 인코딩 완료 ({time.time() - t0:.0f}초), 토큰 벡터 {sum(len(d) for d in D)}개", flush=True)

    res = {"truncation": trunc}
    Dm = np.stack([d.mean(0) for d in D]); Dm /= np.linalg.norm(Dm, axis=1, keepdims=True)
    for qlen in (64, 512):
        m = models.ColBERT("nlpai-lab/KURE-v2", document_length=DOC_LEN, query_length=qlen, device="cpu").float() if qlen != 64 else m0
        qpath = EMB / f"dev_q{qlen}.npy"
        if qpath.exists():
            Q = np.load(qpath).astype(np.float32)
        else:
            Q = np.stack([np.asarray(x) for x in m.encode([q["question"] for q in dev], batch_size=16, is_query=True, show_progress_bar=True)])
            np.save(qpath, Q.astype(np.float16))
        t = time.time()
        S = maxsim_scores(Q, D)
        order = np.argsort(-S, axis=1, kind="stable")[:, :100]
        ranked = [[unit_ids[j] for j in o] for o in order]
        res[f"maxsim_q{qlen}"] = mt = metrics(dev, ranked)
        print(f"MaxSim q{qlen} ({time.time() - t:.0f}초):", {k: round(v, 4) for k, v in mt.items()}, flush=True)
        with open(OUT / f"candidates_step2b_kure-v2-maxsim-q{qlen}_dev.jsonl", "w", encoding="utf-8") as f:
            for i, (q, o) in enumerate(zip(dev, order)):
                f.write(json.dumps(dict(question_id=q["question_id"], unit_ids=[unit_ids[j] for j in o],
                                        scores=[round(float(S[i, j]), 4) for j in o]), ensure_ascii=False) + "\n")
        # 참고: 평균 풀링 단일 벡터 코사인 (질문은 확장 토큰을 뺀 실제 토큰만이 아니라 pylate 출력 전체 평균)
        Qm = Q.mean(1); Qm /= np.linalg.norm(Qm, axis=1, keepdims=True)
        o2 = np.argsort(-(Qm @ Dm.T), axis=1, kind="stable")[:, :100]
        res[f"meanpool_cos_q{qlen}"] = mc = metrics(dev, [[unit_ids[j] for j in o] for o in o2])
        print(f"평균풀링 코사인 q{qlen}:", {k: round(v, 4) for k, v in mc.items()}, flush=True)
    (OUT / "step2b_kure_v2_dev.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: out/step2b_kure_v2_dev.json ({time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
