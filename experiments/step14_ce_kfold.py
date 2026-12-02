"""14단계 (GPU 서버): cross-encoder (bge-reranker-v2-m3) 를 train 질문으로 K조각 교차 학습해서,
LambdaMART 후보 상위 --depth 개 전부에 "그 질문을 본 적 없는 모델" 의 점수를 매긴다.

  train 행 (5,400)  : 질문이 속한 조각을 뺀 나머지 train 질문으로 학습한 모델이 채점 (조각 K개)
  dev, test 행      : train 5,400개 전부로 학습한 모델 하나 ("full") 가 채점 (dev/test 질문은 학습에 쓰지 않는다: 코드에서 검사)
조각 하나가 끝날 때마다 experiments/out/ce14/<조각>.jsonl 로 저장하고, 다시 실행하면 끝난 조각은 건너뛴다 (이어하기).
모두 끝나면 experiments/out/ce14_scores.jsonl 로 합친다  {question_id, unit_ids(depth개), ce}.

입력: data/processed/v3/{corpus,validation,test}.jsonl, experiments/splits/train_ids.txt, dev_ids.txt, experiments/out/ce_cands.jsonl
실행:  nohup python -u experiments/step14_ce_kfold.py > ce.log 2>&1 &
CPU 시험:  python experiments/step14_ce_kfold.py --base /tmp/tiny --smoke --max-len 128
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "v3"
OUT = ROOT / "experiments" / "out"
SPLITS = ROOT / "experiments" / "splits"


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def fmt_t(s):
    return f"{int(s // 3600)}시간 {int(s % 3600 // 60)}분"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="BAAI/bge-reranker-v2-m3")
    ap.add_argument("--name", default="ce14")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--depth", type=int, default=50, help="채점할 후보 수 (후보 100개 중 앞에서부터)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--hn-top", type=int, default=30)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--batch-queries", type=int, default=16)
    ap.add_argument("--micro", type=int, default=2)
    ap.add_argument("--eval-batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    corpus = read_jsonl(DATA / "corpus.jsonl")
    val = {q["question_id"]: q for q in read_jsonl(DATA / "validation.jsonl")}
    test = {q["question_id"]: q for q in read_jsonl(DATA / "test.jsonl")}
    train_ids = (SPLITS / "train_ids.txt").read_text(encoding="utf-8").split()
    dev_ids = set((SPLITS / "dev_ids.txt").read_text(encoding="utf-8").split())
    assert set(train_ids).isdisjoint(dev_ids) and set(train_ids).isdisjoint(test), "train 이 dev/test 와 겹친다"
    cands = {r["question_id"]: r for r in read_jsonl(OUT / "ce_cands.jsonl")}
    assert all(cands[q]["split"] == "train" for q in train_ids)
    text = {d["unit_id"]: d["search_text"] for d in corpus}
    ptype = {d["unit_id"]: d["product_type"] for d in corpus}
    by_type = {}
    for d in corpus:
        by_type.setdefault(d["product_type"], []).append(d["unit_id"])
    qtext = {**{k: v["question"] for k, v in val.items()}, **{k: v["question"] for k, v in test.items()}}
    dev_list = [q for q in cands if cands[q]["split"] == "dev"]
    test_list = [q for q in cands if cands[q]["split"] == "test"]
    assert set(dev_list) == dev_ids and set(test_list) == set(test)
    if a.smoke:
        train_ids, dev_list, test_list = train_ids[:80], dev_list[:20], test_list[:20]
        a.depth, a.folds, a.group, a.batch_queries, a.micro = 10, 2, 4, 8, 2
    rng0 = random.Random(a.seed)
    shuffled = list(train_ids)
    rng0.shuffle(shuffled)
    fold_of = {q: i % a.folds for i, q in enumerate(shuffled)}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    tok = AutoTokenizer.from_pretrained(a.base)
    outdir = OUT / a.name
    outdir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    print(f"장치 {device}, 후보 깊이 {a.depth}, 조각 {a.folds}개 + full, 에폭 {a.epochs}, 훈련 질문 {len(train_ids)}", flush=True)

    def new_model():
        m = AutoModelForSequenceClassification.from_pretrained(a.base, num_labels=1).to(device)
        if device == "cuda":
            m.gradient_checkpointing_enable()
        return m

    def forward(model, qs, ps):
        enc = tok(qs, ps, truncation="longest_first", max_length=a.max_len, padding=True, return_tensors="pt").to(device)
        if device == "cuda":
            with torch.autocast("cuda", dtype=amp_dtype):
                out = model(**enc).logits.squeeze(-1)
        else:
            out = model(**enc).logits.squeeze(-1)
        return out.float()

    def train_model(qids, label):
        model = new_model()
        model.train()
        scaler = torch.cuda.amp.GradScaler() if (device == "cuda" and not use_bf16) else None
        rng = random.Random(a.seed)
        steps_ep = max(1, len(qids) // a.batch_queries)
        total = steps_ep * a.epochs
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
        warm = max(1, int(0.1 * total))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))
        G = a.group
        t0, step = time.time(), 0

        def group_for(qid):
            gold = list(val[qid]["reference_unit_ids"])
            g = rng.choice(gold)
            pool = [u for u in cands[qid]["unit_ids"][:a.hn_top] if u not in gold]
            same = [u for u in pool if ptype[u] == ptype[g]]
            pick = rng.sample(same, min(len(same), (G - 1) // 2)) if same else []
            rest = [u for u in pool if u not in pick]
            rng.shuffle(rest)
            negs = (pick + rest)[:G - 1]
            while len(negs) < G - 1:
                u = rng.choice(by_type[ptype[g]])
                if u not in gold and u not in negs:
                    negs.append(u)
            rng.shuffle(negs)
            return [g] + negs

        for ep in range(a.epochs):
            qs = list(qids)
            rng.shuffle(qs)
            run, nl = 0.0, 0
            for s in range(steps_ep):
                batch = qs[s * a.batch_queries:(s + 1) * a.batch_queries]
                for m in range(0, len(batch), a.micro):
                    mq = batch[m:m + a.micro]
                    gs = [group_for(q) for q in mq]
                    ql = [qtext[q] for q, g in zip(mq, gs) for _ in g]
                    pl = [text[u] for g in gs for u in g]
                    logits = forward(model, ql, pl).view(len(mq), G)
                    loss = torch.nn.functional.cross_entropy(logits, torch.zeros(len(mq), dtype=torch.long, device=device), reduction="sum") / len(batch)
                    (scaler.scale(loss) if scaler else loss).backward()
                    run += float(loss.detach()) * len(batch); nl += len(mq)
                if scaler:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if scaler:
                    scaler.step(opt); scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                if step in (5, 20) or step % 50 == 0:
                    el = time.time() - t0
                    print(f"  [{label}] step {step}/{total} loss {run / max(1, nl):.4f}  이 모델 학습 예상 {fmt_t(el / step * total)}", flush=True)
        model.eval()
        return model

    @torch.no_grad()
    def score(model, qids, label):
        pairs = [(qi, u) for qi, q in enumerate(qids) for u in cands[q]["unit_ids"][:a.depth]]
        order = sorted(range(len(pairs)), key=lambda i: len(text[pairs[i][1]]) + len(qtext[qids[pairs[i][0]]]))
        res = [0.0] * len(pairs)
        t0 = time.time()
        for n, s in enumerate(range(0, len(order), a.eval_batch)):
            idx = order[s:s + a.eval_batch]
            sc = forward(model, [qtext[qids[pairs[i][0]]] for i in idx], [text[pairs[i][1]] for i in idx]).cpu().numpy()
            for i, v in zip(idx, sc):
                res[i] = float(v)
            if n in (5, 30) or n % 400 == 0:
                done = s + len(idx)
                el = time.time() - t0
                print(f"  [{label}] 채점 {done}/{len(order)} 쌍, {done / el:.0f}쌍/초, 남은 시간 {fmt_t(el / done * (len(order) - done))}", flush=True)
        out, p = [], 0
        for q in qids:
            n = min(a.depth, len(cands[q]["unit_ids"]))
            out.append(dict(question_id=q, unit_ids=cands[q]["unit_ids"][:n], ce=[round(x, 5) for x in res[p:p + n]]))
            p += n
        return out

    def write(path, rows):
        tmp = Path(str(path) + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp.replace(path)

    jobs = [(f"fold{f}", [q for q in train_ids if fold_of[q] != f], [q for q in train_ids if fold_of[q] == f]) for f in range(a.folds)]
    jobs.append(("full", list(train_ids), dev_list + test_list))
    for name, tr, tg in jobs:
        path = outdir / f"{name}.jsonl"
        if path.exists():
            print(f"[{name}] 이미 있음, 건너뜀", flush=True)
            continue
        assert not (set(tr) & set(tg)), "학습 질문이 채점 질문과 겹친다 (누수)"
        assert all(q in set(train_ids) for q in tr), "train 이 아닌 질문이 학습에 들어갔다"
        print(f"\n[{name}] 학습 질문 {len(tr)}개 → 채점 질문 {len(tg)}개 (누수 검사 통과). 경과 {fmt_t(time.time() - t_all)}", flush=True)
        model = train_model(tr, name)
        rows = score(model, tg, name)
        write(path, rows)
        print(f"[{name}] 저장: {path.name}. 경과 {fmt_t(time.time() - t_all)}", flush=True)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    merged = []
    for name, _, _ in jobs:
        merged += read_jsonl(outdir / f"{name}.jsonl")
    write(OUT / (a.name + "_scores.jsonl"), merged)
    print(f"\n전부 끝: {a.name}_scores.jsonl ({len(merged)}행). 총 {fmt_t(time.time() - t_all)}", flush=True)


if __name__ == "__main__":
    main()
