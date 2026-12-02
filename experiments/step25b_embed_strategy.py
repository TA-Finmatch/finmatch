"""25단계 보조: 투자전략 글(strategy 필드)만 미세조정 안 한 bge-m3 로 임베딩한다 (3,930개). 상품명·속성은 넣지 않는다 (strategy 가 비면 상품명).
실행 (저장소 루트):  python3 experiments/step25b_embed_strategy.py [--device cpu|mps] [--batch-size 8] [--max-len 512]
출력: experiments/out/embeddings/bge-m3-strategy/corpus.npy  (3930 x 1024, L2 정규화 전 값)
시험: python3 experiments/step25b_embed_strategy.py --base /tmp/tiny --limit 20 --name tiny-strategy
"""
import argparse, json, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="BAAI/bge-m3"); ap.add_argument("--name", default="bge-m3-strategy")
    ap.add_argument("--device", default=None); ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=512); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from sentence_transformers import SentenceTransformer
    corpus = [json.loads(l) for l in open(ROOT / "data/processed/v3/corpus.jsonl", encoding="utf-8") if l.strip()]
    texts = [(d.get("strategy") or "").strip() or d["fund_name"] for d in corpus]
    if a.limit:
        texts = texts[:a.limit]
    kw = {"device": a.device} if a.device else {}
    model = SentenceTransformer(a.base, **kw); model.max_seq_length = a.max_len
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))          # 길이순으로 묶어 빠르게
    t0 = time.time(); out = np.zeros((len(texts), model.get_sentence_embedding_dimension()), dtype=np.float32)
    for s in range(0, len(order), 256):
        idx = order[s:s + 256]
        out[idx] = model.encode([texts[i] for i in idx], batch_size=a.batch_size, show_progress_bar=False)
        print(f"  {s + len(idx)}/{len(texts)} ({time.time() - t0:.0f}초)", flush=True)
    d = ROOT / "experiments/out/embeddings" / a.name; d.mkdir(parents=True, exist_ok=True)
    np.save(d / "corpus.npy", out); print("저장:", d / "corpus.npy", out.shape)


if __name__ == "__main__":
    main()
