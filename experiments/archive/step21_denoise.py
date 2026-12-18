"""21단계: 어려운 부정 예시 정제 (RocketQA 방식). 정답으로 표시되지 않았지만 정답 같은 후보를 부정 예시에서 뺀다.
의심 기준 (둘 다 모델·규칙 기반이며 사람의 독립 판정이 아니다):
  rule : 질문에서 규칙으로 뽑은 조건 (위험등급·상품유형·만기·세제·납입) 을 모두 만족하고, 정답과 속성 (유형·위험·세제·만기·납입·계좌) 이 모두 같은 후보
  ce   : 학습하지 않은 cross-encoder (bge-reranker-v2-m3 그대로) 점수가 그 질문의 가장 낮은 정답 점수 - margin 이상인 후보
  both : rule 또는 ce 에 걸린 후보 (합집합)
train 5,400개 질문만 쓴다 (코드에서 검사). 정답 라벨과 질문 글만 쓰므로 dev/test 정보는 들어가지 않는다.
명령:
  python experiments/archive/step21_denoise.py pools                      # CPU: 후보 풀 + 규칙 의심 통계
  python -u experiments/archive/step21_denoise.py score [--base ...]      # GPU: 풀 후보와 정답의 cross-encoder 점수 (이어하기 가능)
  python experiments/archive/step21_denoise.py stats                      # CPU: 점수 점검과 의심 비율
CPU 시험: python experiments/archive/step21_denoise.py score --base /tmp/tiny --smoke
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 최종 파이프라인 (experiments/)
sys.path.insert(0, str(Path(__file__).resolve().parent))
DATA, OUT, SPLITS = ROOT / "data" / "processed" / "v3", ROOT / "experiments" / "out", ROOT / "experiments" / "splits"
POOLS, CE = OUT / "denoise_pools.jsonl", OUT / "denoise_ce.jsonl"
HN_TOP = 30


def rj(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def attr_key(d):
    return (d["product_type"], d["risk_grade"], d["tax_type"], d["maturity_type"], d["payment_type"], d["account_type"])


class Rule:
    """규칙 의심 판정기. corpus/단위 속성과 질문 조건만 쓴다."""
    def __init__(self, corpus):
        import step7_aux_eval as s7
        self.s7, self.by = s7, {d["unit_id"]: d for d in corpus}
        self._c = {}

    def cons(self, q):
        if q["question_id"] not in self._c:
            self._c[q["question_id"]] = self.s7.extract_constraints(q["question"])
        return self._c[q["question_id"]]

    def suspect(self, q, u):
        d = self.by[u]
        gk = {attr_key(self.by[g]) for g in q["reference_unit_ids"]}
        if attr_key(d) not in gk:
            return False
        return all(self.s7.satisfies(k, v, d) for k, (v, _) in self.cons(q).items())


def load_train():
    corpus = rj(DATA / "corpus.jsonl"); val = rj(DATA / "validation.jsonl")
    tr = set((SPLITS / "train_ids.txt").read_text().split()); dv = set((SPLITS / "dev_ids.txt").read_text().split())
    assert tr.isdisjoint(dv)
    return corpus, val, [q for q in val if q["question_id"] in tr]


def cmd_pools(a):
    corpus, val, train_q = load_train()
    uid = [d["unit_id"] for d in corpus]
    base = {r["question_id"]: r["unit_ids"] for r in rj(OUT / "candidates_baseline_validation.jsonl")}
    C = np.load(OUT / "embeddings" / "bge-m3-ft" / "corpus.npy"); Qa = np.load(OUT / "embeddings" / "bge-m3-ft" / "validation.npy")
    pos = {q["question_id"]: i for i, q in enumerate(val)}
    rule = Rule(corpus)
    n = ns = 0
    with open(POOLS, "w", encoding="utf-8") as f:
        for s0 in range(0, len(train_q), 500):
            ch = train_q[s0:s0 + 500]
            S = Qa[[pos[q["question_id"]] for q in ch]] @ C.T
            top = np.argsort(-S, 1)[:, :40]
            for q, row in zip(ch, top):
                g = set(q["reference_unit_ids"])
                pool = []
                for u in base[q["question_id"]][:HN_TOP] + [uid[j] for j in row[:HN_TOP]]:
                    if u not in g and u not in pool:
                        pool.append(u)
                sus = [u for u in pool if rule.suspect(q, u)]
                n += len(pool); ns += len(sus)
                f.write(json.dumps(dict(question_id=q["question_id"], gold=sorted(g), pool=pool, rule=sus), ensure_ascii=False) + "\n")
    print(f"풀 {len(train_q)}개 질문, 후보 {n}개 중 규칙 의심 {ns}개 ({ns / n:.1%}) → {POOLS.name}")


def cmd_score(a):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    corpus, val, train_q = load_train()
    text = {d["unit_id"]: d["search_text"] for d in corpus}
    qtext = {q["question_id"]: q["question"] for q in train_q}
    pools = rj(POOLS)
    assert all(r["question_id"] in qtext for r in pools), "풀에 train 이 아닌 질문이 있다"
    if a.smoke:
        pools = pools[:20]
    out_path = Path(str(CE).replace(".jsonl", "_smoke.jsonl")) if a.smoke else CE
    done = {r["question_id"] for r in rj(out_path)} if out_path.exists() else set()
    todo = [r for r in pools if r["question_id"] not in done]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForSequenceClassification.from_pretrained(a.base, num_labels=1).to(dev).eval()
    use_bf16 = dev == "cuda" and torch.cuda.is_bf16_supported()
    print(f"모델 {a.base} ({dev}), 남은 질문 {len(todo)} (이미 {len(done)})", flush=True)
    t0 = time.time()
    chunk = 100
    with open(out_path, "a", encoding="utf-8") as f:
        for s0 in range(0, len(todo), chunk):
            ch = todo[s0:s0 + chunk]
            pairs = [(ri, u) for ri, r in enumerate(ch) for u in r["gold"] + r["pool"][:a.depth * 2]]
            order = sorted(range(len(pairs)), key=lambda i: len(text[pairs[i][1]]))
            res = [None] * len(pairs)
            with torch.no_grad():
                for b in range(0, len(order), a.batch):
                    idx = order[b:b + a.batch]
                    enc = tok([qtext[ch[pairs[i][0]]["question_id"]] for i in idx], [text[pairs[i][1]] for i in idx], truncation="longest_first",
                              max_length=a.max_len, padding=True, return_tensors="pt").to(dev)
                    if dev == "cuda":
                        with torch.autocast("cuda", dtype=torch.bfloat16 if use_bf16 else torch.float16):
                            sc = model(**enc).logits.squeeze(-1)
                    else:
                        sc = model(**enc).logits.squeeze(-1)
                    for i, v in zip(idx, sc.float().cpu().numpy()):
                        res[i] = float(v)
            per = [dict() for _ in ch]
            for (ri, u), v in zip(pairs, res):
                per[ri][u] = v
            for r, d in zip(ch, per):
                f.write(json.dumps(dict(question_id=r["question_id"], scores=d), ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {s0 + len(ch)}/{len(todo)} 질문 ({time.time() - t0:.0f}초)", flush=True)
    print(f"완료 → {out_path.name}")


def ce_suspects(pool_row, scores, margin):
    """정답 중 가장 낮은 점수 - margin 이상인 후보. 점수 없는 후보는 거르지 않는다."""
    g = [scores[u] for u in pool_row["gold"] if u in scores]
    if not g:
        return []
    thr = min(g) - margin
    return [u for u in pool_row["pool"] if u in scores and scores[u] >= thr]


def cmd_stats(a):
    pools = {r["question_id"]: r for r in rj(POOLS)}
    ce = {r["question_id"]: r["scores"] for r in rj(CE)}
    n = nr = nc = nb = nboth = tot_g = 0
    auc = []
    for qid, r in pools.items():
        if qid not in ce:
            continue
        s = ce[qid]
        rs = set(r["rule"]); cs = set(ce_suspects(r, s, a.margin))
        used = [u for u in r["pool"] if u in s]
        n += len(used); nr += len(rs & set(used)); nc += len(cs); nb += len(rs | cs); nboth += len(rs & cs)
        g = [s[u] for u in r["gold"] if u in s]
        if g and used:
            auc.append(np.mean([(x > s[u]) + 0.5 * (x == s[u]) for x in g for u in used]))
    print(f"점수 있는 질문 {len(auc)}개, 후보 {n}개. 정답 > 후보 쌍체 AUC {np.mean(auc):.3f}")
    print(f"의심 비율 (margin {a.margin}): rule {nr / n:.1%}  ce {nc / n:.1%}  둘 다 {nboth / n:.1%}  합집합 {nb / n:.1%}")


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pools")
    s = sub.add_parser("score"); s.add_argument("--base", default="BAAI/bge-reranker-v2-m3"); s.add_argument("--max-len", type=int, default=512)
    s.add_argument("--batch", type=int, default=32); s.add_argument("--depth", type=int, default=30, help="풀 앞쪽 depth*2 개까지 점수를 낸다"); s.add_argument("--smoke", action="store_true")
    s = sub.add_parser("stats"); s.add_argument("--margin", type=float, default=0.0)
    a = ap.parse_args()
    {"pools": cmd_pools, "score": cmd_score, "stats": cmd_stats}[a.cmd](a)


if __name__ == "__main__":
    main()
