"""2c단계 (CPU): KURE-v2 기본 모델 (ColBERT, MaxSim) 단독 검색을 validation 6,400개 전체로 채점한다.

step2 의 ko-sroberta / KURE-v1 / bge-m3 행 (validation 6,400개 질문, R@3·NDCG@3·R@100) 과 같은 질문 집합으로 맞추기 위한 것.
문서 토큰 벡터는 step2b 가 저장한 out/embeddings/kure-v2-colbert/corpus_tokens.npz (문서 한도 512) 를 그대로 쓴다.
질문 한도 512 (잘림 없음, step2 와 같은 한도) 와 64 (모델 기본) 두 가지. test.jsonl 은 열지 않는다.
MaxSim 은 문서를 길이순으로 묶어 조각마다 최대 길이로 채운 뒤 행렬곱 → 최대 → 합 으로 계산한다 (step2b 의 scatter 방식과 같은 값, 더 빠름).
출력: out/step2c_kure_v2_val6400.json (전체 + 질문 유형별), out/candidates_step2c_kure-v2-maxsim-q<한도>_validation.jsonl
실행: venv_pylate/bin/python experiments/step2c_kure_v2_val6400.py   (step2b 와 같은 별도 가상환경)
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step2b_kure_v2_colbert import DATA, DOC_LEN, EMB, OUT, ev, read_jsonl  # noqa: E402

KS = (3, 5, 10, 20)


def doc_chunks(docs, size=64):
    """길이순으로 size 개씩 묶어 (원래 번호, (n*L, 128) 텐서, n, L). 모자란 칸은 그 문서의 첫 토큰 벡터로 채운다
    (같은 벡터를 반복해도 최대값은 그대로라 마스크가 필요 없다)."""
    order = np.argsort([len(d) for d in docs])
    out = []
    for s in range(0, len(order), size):
        idx = order[s:s + size]
        L = max(len(docs[i]) for i in idx)
        P = np.zeros((len(idx), L, docs[0].shape[1]), np.float32)
        for r, i in enumerate(idx):
            P[r, :len(docs[i])] = docs[i]; P[r, len(docs[i]):] = docs[i][0]
        out.append((torch.from_numpy(idx), torch.from_numpy(P.reshape(-1, P.shape[2]).T.copy()), len(idx), L))
    return out


@torch.inference_mode()
def maxsim(Q, chunks, nd, q_batch=16):
    out = np.zeros((len(Q), nd), np.float32)
    Qt = torch.from_numpy(Q.astype(np.float32))
    for s in range(0, len(Q), q_batch):
        qb = Qt[s:s + q_batch]
        b, Lq, dim = qb.shape
        flat = qb.reshape(b * Lq, dim)
        res = torch.empty((b, nd))
        for idx, PT, n, L in chunks:
            res[:, idx] = (flat @ PT).reshape(b * Lq, n, L).amax(2).reshape(b, Lq, n).sum(1)
        out[s:s + b] = res.numpy()
    return out


def metrics(qs, ranked):
    acc = defaultdict(lambda: defaultdict(list))
    for q, top in zip(qs, ranked):
        g = set(q["reference_unit_ids"])
        for grp in ("전체", q["query_type"]):
            for k in KS:
                acc[grp][f"R@{k}"].append(ev.recall_at_k(top, g, k)); acc[grp][f"NDCG@{k}"].append(ev.ndcg_at_k(top, g, k))
            acc[grp]["R@100"].append(ev.recall_at_k(top, g, 100))
    return {grp: {"n": len(d["R@3"]), **{k: float(np.mean(v)) for k, v in d.items()}} for grp, d in acc.items()}


def main():
    from pylate import models
    t0 = time.time()
    corpus = read_jsonl(DATA / "corpus.jsonl")
    unit_ids = [d["unit_id"] for d in corpus]
    val = read_jsonl(DATA / "validation.jsonl")
    assert len(val) == 6400
    dev_ids = set((Path(__file__).resolve().parent / "splits" / "dev_ids.txt").read_text(encoding="utf-8").split())
    z = np.load(EMB / "corpus_tokens.npz")
    D = [d.astype(np.float32) for d in np.split(z["flat"], np.cumsum(z["lens"])[:-1])]
    chunks = doc_chunks(D)
    res = {}
    for qlen in (64, 512):
        qpath = EMB / f"validation6400_q{qlen}.npy"
        if qpath.exists():
            Q = np.load(qpath).astype(np.float32)
        else:
            m = models.ColBERT("nlpai-lab/KURE-v2", document_length=DOC_LEN, query_length=qlen, device="cpu").float()
            Q = np.stack([np.asarray(x) for x in m.encode([q["question"] for q in val], batch_size=16, is_query=True, show_progress_bar=True)])
            np.save(qpath, Q.astype(np.float16))
        print(f"q{qlen} 질문 인코딩 완료 ({time.time() - t0:.0f}초)", flush=True)
        t = time.time()
        S = maxsim(Q, chunks, len(D))
        order = np.argsort(-S, axis=1, kind="stable")[:, :100]
        ranked = [[unit_ids[j] for j in o] for o in order]
        r = metrics(val, ranked)
        dsel = [i for i, q in enumerate(val) if q["question_id"] in dev_ids]
        r["dev1000_check"] = metrics([val[i] for i in dsel], [ranked[i] for i in dsel])["전체"]
        res[f"maxsim_q{qlen}"] = r
        a = r["전체"]
        print(f"MaxSim q{qlen} ({time.time() - t:.0f}초) 6,400개: R@3 {a['R@3']:.4f} NDCG@3 {a['NDCG@3']:.4f} R@100 {a['R@100']:.4f} | "
              f"dev 부분 NDCG@3 {r['dev1000_check']['NDCG@3']:.4f}", flush=True)
        with open(OUT / f"candidates_step2c_kure-v2-maxsim-q{qlen}_validation.jsonl", "w", encoding="utf-8") as f:
            for i, (q, o) in enumerate(zip(val, order)):
                f.write(json.dumps(dict(question_id=q["question_id"], unit_ids=[unit_ids[j] for j in o],
                                        scores=[round(float(S[i, j]), 4) for j in o]), ensure_ascii=False) + "\n")
        (OUT / "step2c_kure_v2_val6400.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: out/step2c_kure_v2_val6400.json ({time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
