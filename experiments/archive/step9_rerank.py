"""9단계: cross-encoder 재순위화 (bge-reranker-v2-m3 파인튜닝, GPU 서버에서 train).

흐름
  prep  (맥북/클라우드, GPU 불필요): train 5,400개 질문의 "현재 최고 파이프라인" 후보를 만든다.
        누수 방지: train 을 5 조각으로 나눠, 한 조각의 후보는 나머지 4 조각으로만 만든 확장 (질문 글 자신은 재료에서 빠짐).
        A = step5 (TF-IDF + 확장 + 유형), B = A + bge-m3-ft 임베딩. 둘의 상위 후보 중 정답 아닌 것이 어려운 부정 예시.
        (※ bge-m3-ft 는 train 질문으로 학습돼서 B 의 train 점수는 실제보다 좋게 나온다. 그래서 A 도 같이 쓴다.)
        → experiments/out/rerank_train_cands.jsonl
  train (GPU 서버): 질문 1개 = 정답 1개 + 어려운 부정 예시 (group-1)개, 그룹 안 softmax 손실.
        매 에폭 끝에 dev 1,000개의 현재 후보 상위 K개를 다시 매겨 NDCG@3 를 재고 (점수 섞기 비율 w 도 dev 에서 고름), 가장 좋은 에폭을 저장.
        dev/test 질문은 학습에 쓰지 않는다 (코드에서 검사). 끝나면 최고 에폭으로 dev 와 test 후보 상위 K개를 한 번씩 채점해 저장.
        → experiments/out/rerank_<이름>_{dev,test}.jsonl, rerank_<이름>_report.json
  eval  (맥북): 저장된 점수로 w 를 dev 에서 고르고 test 를 채점 (seen/unseen 포함). GPU 불필요.

실행 (저장소 루트에서):
    python3 experiments/archive/step9_rerank.py prep                                   # 한 번 (클라우드에서 만들어 둠)
    python -u experiments/archive/step9_rerank.py train --name rr-v2m3                  # GPU 서버
    python3 experiments/archive/step9_rerank.py eval --name rr-v2m3                     # 맥북
CPU 시험:
    python experiments/archive/step9_rerank.py make-tiny /tmp/tiny
    python experiments/archive/step9_rerank.py train --base /tmp/tiny --name rr-tiny --smoke
"""
import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 최종 파이프라인 (experiments/)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluation as ev  # noqa: E402

DATA = ROOT / "data" / "processed" / "v3"
OUT = ROOT / "experiments" / "out"
SPLITS = ROOT / "experiments" / "splits"
TRAIN_CANDS = OUT / "rerank_train_cands.jsonl"
WS = [round(0.1 * i, 1) for i in range(11)]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_split_ids():
    train_ids = set((SPLITS / "train_ids.txt").read_text(encoding="utf-8").split())
    dev_ids = set((SPLITS / "dev_ids.txt").read_text(encoding="utf-8").split())
    return train_ids, dev_ids


# ── prep: train 후보 (5조각 교차) ───────────────────────────
def cmd_prep(a):
    import step5_expand as s5
    import step6_embed_combine as s6
    D = s5.Data()
    train_idx, dev_idx = s5.load_split(D)
    chosen = json.loads((OUT / "step6_chosen.json").read_text(encoding="utf-8"))
    r_full = chosen["recipe"]
    r_a = {k: v for k, v in r_full.items() if k != "delta"}
    print(f"후보 설정 B = {chosen['name']}, A = 임베딩 뺀 step5. train {len(train_idx)}개를 {a.folds}조각으로 나눈다")
    rng = random.Random(0)
    order = list(train_idx)
    rng.shuffle(order)
    folds = [order[i::a.folds] for i in range(a.folds)]
    rows, hit = [], defaultdict(list)
    for f, tgt_idx in enumerate(folds):
        fit_idx = [i for i in train_idx if i not in set(tgt_idx)]
        tgt_qs = [D.val[i] for i in tgt_idx]
        assert not ({D.val[i]["question_id"] for i in fit_idx} & {q["question_id"] for q in tgt_qs})
        C = s5.Components(D, fit_idx, tgt_qs, [D.t_val[i] for i in tgt_idx])
        E = {m: s6.emb_cos(m, "validation", tgt_idx) for m in r_full.get("delta", {})}
        SA = s6.score6(C, r_a, E)
        SB = s6.score6(C, r_full, E)
        oa, ob = s5.top_ranked(SA, a.depth), s5.top_ranked(SB, a.depth)
        for q, x, y in zip(tgt_qs, oa, ob):
            ua, ub = [D.unit_ids[j] for j in x], [D.unit_ids[j] for j in y]
            gold = set(q["reference_unit_ids"])
            hit["A@30"].append(len(gold & set(ua[:30])) / len(gold))
            hit["B@30"].append(len(gold & set(ub[:30])) / len(gold))
            rows.append(dict(question_id=q["question_id"], a=ua, b=ub))
        print(f"  조각 {f + 1}/{a.folds} 완료 (재료 {len(fit_idx)}개 → 대상 {len(tgt_qs)}개)")
    write_jsonl(TRAIN_CANDS, rows)
    print("train 후보 정답 포함률 (상위 30): " + ", ".join(f"{k} {np.mean(v):.3f}" for k, v in hit.items()))
    print(f"저장: {TRAIN_CANDS.name} ({len(rows)}개)")


# ── 소형 모델 ───────────────────────────────────────────────
def cmd_make_tiny(a):
    import step8_finetune as s8
    s8.make_tiny(a.path)


# ── 데이터 ──────────────────────────────────────────────────
def load_data(a):
    corpus = read_jsonl(DATA / "corpus.jsonl")
    val = read_jsonl(DATA / "validation.jsonl")
    test = read_jsonl(DATA / "test.jsonl")
    train_ids, dev_ids = load_split_ids()
    test_ids = {q["question_id"] for q in test}
    val_ids = {q["question_id"] for q in val}
    assert train_ids.isdisjoint(dev_ids) and train_ids.isdisjoint(test_ids), "train 과 dev/test 가 겹친다"
    assert train_ids | dev_ids == val_ids
    train_q = [q for q in val if q["question_id"] in train_ids]
    dev_q = [q for q in val if q["question_id"] in dev_ids]
    bad = {q["question"] for q in dev_q} | {q["question"] for q in test}
    assert all(q["question"] not in bad for q in train_q), "train 질문 글이 dev/test 와 똑같다"
    return corpus, train_q, dev_q, test


def ndcg_from_lists(qs, lists, k=3):
    n3, r3, r100 = [], [], []
    for q, top in zip(qs, lists):
        gold = set(q["reference_unit_ids"])
        n3.append(ev.ndcg_at_k(top, gold, k))
        r3.append(ev.recall_at_k(top, gold, k))
        r100.append(ev.recall_at_k(top, gold, 100))
    return dict(NDCG3=float(np.mean(n3)), R3=float(np.mean(r3)), R100=float(np.mean(r100)))


def mm(x):
    x = np.asarray(x, dtype=np.float64)
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi - lo > 1e-12 else np.zeros_like(x)


def fuse_lists(cands, w):
    """cands: [{unit_ids(전체), first(앞 K개 1차 점수), ce(앞 K개)}] → 질문별 최종 순서. 앞 K개만 다시 섞고 나머지는 그대로 뒤에."""
    out = []
    for c in cands:
        k = len(c["ce"])
        s = w * mm(c["ce"]) + (1 - w) * mm(c["first"][:k])
        idx = np.argsort(-s, kind="stable")
        out.append([c["unit_ids"][i] for i in idx] + list(c["unit_ids"][k:]))
    return out


# ── 학습 ────────────────────────────────────────────────────
def cmd_train(a):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    t0 = time.time()
    corpus, train_q, dev_q, test = load_data(a)
    text = {d["unit_id"]: d["search_text"] for d in corpus}
    ptype = {d["unit_id"]: d["product_type"] for d in corpus}
    tc = {r["question_id"]: r for r in read_jsonl(TRAIN_CANDS)}
    assert {q["question_id"] for q in train_q} <= set(tc), "rerank_train_cands.jsonl 이 train 질문을 다 담지 않았다 (prep 다시)"
    dev_c = {r["question_id"]: r for r in read_jsonl(OUT / "candidates_step6_dev.jsonl")}
    test_c = {r["question_id"]: r for r in read_jsonl(OUT / "candidates_step6_test.jsonl")}
    if a.smoke:
        train_q, dev_q, test = train_q[:60], dev_q[:40], test[:30]
    K = a.top_k
    dev_cands = [dict(question_id=q["question_id"], unit_ids=dev_c[q["question_id"]]["unit_ids"],
                      first=dev_c[q["question_id"]]["scores"]) for q in dev_q]
    test_cands = [dict(question_id=q["question_id"], unit_ids=test_c[q["question_id"]]["unit_ids"],
                       first=test_c[q["question_id"]]["scores"]) for q in test]
    cover = np.mean([len(set(q["reference_unit_ids"]) & set(c["unit_ids"][:K])) / len(q["reference_unit_ids"]) for q, c in zip(dev_q, dev_cands)])
    print(f"train {len(train_q)}, dev {len(dev_q)}, test {len(test)} (누수 검사 통과). dev 후보 상위 {K} 안 정답 포함률 {cover:.3f} = 재순위화 상한")

    dev_type = torch.cuda.is_available()
    device = "cuda" if dev_type else "cpu"
    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForSequenceClassification.from_pretrained(a.base, num_labels=1).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"모델 {a.base}: 파라미터 {n_par / 1e6:.0f}M, 장치 {device}, 최대 길이 {a.max_len}")
    if a.grad_ckpt and device == "cuda":
        model.gradient_checkpointing_enable()
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16 = device == "cuda" and not use_bf16
    scaler = torch.cuda.amp.GradScaler() if use_fp16 else None
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    def forward(qs, ps):
        enc = tok(qs, ps, truncation="longest_first", max_length=a.max_len, padding=True, return_tensors="pt").to(device)
        if device == "cuda":
            with torch.autocast("cuda", dtype=amp_dtype):
                out = model(**enc).logits.squeeze(-1)
        else:
            out = model(**enc).logits.squeeze(-1)
        return out.float()

    @torch.no_grad()
    def score_cands(cands):
        model.eval()
        pairs = []
        for ci, c in enumerate(cands):
            q = qtext[c["question_id"]]
            for u in c["unit_ids"][:K]:
                pairs.append((ci, q, text[u]))
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1]) + len(pairs[i][2]))
        res = [None] * len(pairs)
        for s in range(0, len(order), a.eval_batch):
            idx = order[s:s + a.eval_batch]
            sc = forward([pairs[i][1] for i in idx], [pairs[i][2] for i in idx]).cpu().numpy()
            for i, v in zip(idx, sc):
                res[i] = float(v)
        out, p = [], 0
        for c in cands:
            n = min(K, len(c["unit_ids"]))
            out.append(dict(c, ce=res[p:p + n]))
            p += n
        model.train()
        return out

    qtext = {q["question_id"]: q["question"] for q in train_q + dev_q + test}

    def dev_eval(scored):
        base = ndcg_from_lists(dev_q, fuse_lists(scored, 0.0))
        grid = {w: ndcg_from_lists(dev_q, fuse_lists(scored, w)) for w in WS}
        bw = max(WS, key=lambda w: grid[w]["NDCG3"])
        return base, grid, bw

    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    G = a.group

    def sample_group(q):
        gold = set(q["reference_unit_ids"])
        r = tc[q["question_id"]]
        pa = [u for u in r["a"][:a.hn_top] if u not in gold]
        pb = [u for u in r["b"][:a.hn_top] if u not in gold]
        pool_all = list(dict.fromkeys(pa + pb))
        g = rng.choice(q["reference_unit_ids"])
        same = [u for u in pool_all if ptype[u] == ptype[g]]
        negs = []
        for src in (pa, pb):                              # A, B 에서 번갈아 (같은 유형 우선)
            cand = [u for u in src if u in same] or src
            negs += rng.sample(cand, min(len(cand), (G - 1 + 1) // 2))
        negs = list(dict.fromkeys(negs))
        rest = [u for u in pool_all if u not in negs]
        rng.shuffle(rest)
        negs = (negs + rest)[:G - 1]
        while len(negs) < G - 1:                           # 후보가 모자라면 같은 유형 무작위
            u = rng.choice([x for x in text if ptype[x] == ptype[g]])
            if u not in gold and u not in negs:
                negs.append(u)
        rng.shuffle(negs)
        return [g] + negs

    steps_per_epoch = max(1, len(train_q) // a.batch_queries)
    total = steps_per_epoch * a.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    warm = max(1, int(0.1 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))

    best_dir = OUT / "rerank" / a.name / "best"
    best, history = None, []
    model.train()
    z0 = score_cands(dev_cands)
    b0, g0, w0 = dev_eval(z0)
    print(f"[학습 전] dev 1차(w=0) NDCG@3 {b0['NDCG3']:.4f} | 재순위화만(w=1) {g0[1.0]['NDCG3']:.4f} | 최적 w={w0} {g0[w0]['NDCG3']:.4f}")
    history.append(dict(epoch=0, base=b0, ce_only=g0[1.0], best_w=w0, best=g0[w0]))
    step = 0
    for ep in range(1, a.epochs + 1):
        qs = list(train_q)
        rng.shuffle(qs)
        run_loss, n_loss = 0.0, 0
        for s in range(steps_per_epoch):
            batch = qs[s * a.batch_queries:(s + 1) * a.batch_queries]
            for m in range(0, len(batch), a.micro):
                mq = batch[m:m + a.micro]
                gs = [sample_group(q) for q in mq]
                qlist = [q["question"] for q, g in zip(mq, gs) for _ in g]
                plist = [text[u] for g in gs for u in g]
                logits = forward(qlist, plist).view(len(mq), G)
                loss = torch.nn.functional.cross_entropy(logits, torch.zeros(len(mq), dtype=torch.long, device=device), reduction="sum") / len(batch)
                if scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                run_loss += float(loss) * len(batch)
                n_loss += len(mq)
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
            if step % 20 == 0 or step == 1:
                print(f"  에폭 {ep} step {step}/{total} loss {run_loss / max(1, n_loss):.4f} ({(time.time() - t0) / 60:.1f}분 경과)", flush=True)
        scored = score_cands(dev_cands)
        base, grid, bw = dev_eval(scored)
        history.append(dict(epoch=ep, base=base, ce_only=grid[1.0], best_w=bw, best=grid[bw]))
        mark = ""
        if best is None or grid[bw]["NDCG3"] > best["best"]["NDCG3"]:
            best = history[-1]
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_dir)
            tok.save_pretrained(best_dir)
            mark = "  ← 최고, 저장"
        print(f"[에폭 {ep}] dev 재순위화만 NDCG@3 {grid[1.0]['NDCG3']:.4f} | 최적 w={bw} NDCG@3 {grid[bw]['NDCG3']:.4f} R@3 {grid[bw]['R3']:.4f} (1차 {base['NDCG3']:.4f}){mark}", flush=True)
    if best is None:
        raise SystemExit("저장된 에폭이 없다")
    if best["best"]["NDCG3"] <= b0["NDCG3"]:
        print("[경고] 어떤 에폭도 1차 순위보다 dev NDCG@3 가 높지 않다")

    # 최고 에폭으로 dev, test 한 번씩 채점해서 저장
    model = AutoModelForSequenceClassification.from_pretrained(best_dir, num_labels=1).to(device)
    dev_final = score_cands(dev_cands)
    test_final = score_cands(test_cands)
    suffix = "_smoke" if a.smoke else ""
    write_jsonl(OUT / f"rerank_{a.name}_dev{suffix}.jsonl", dev_final)
    write_jsonl(OUT / f"rerank_{a.name}_test{suffix}.jsonl", test_final)
    report = dict(name=a.name, base=a.base, args=vars(a), n_train=len(train_q), n_dev=len(dev_q), n_test=len(test),
                  dev_cover_at_K=float(cover), history=history, best_epoch=best["epoch"], train_minutes=round((time.time() - t0) / 60, 1))
    (OUT / f"rerank_{a.name}_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: rerank_{a.name}_dev/test{suffix}.jsonl, rerank_{a.name}_report.json ({report['train_minutes']}분)")


# ── 평가 (맥북) ─────────────────────────────────────────────
def cmd_eval(a):
    suffix = "_smoke" if a.smoke else ""
    val = read_jsonl(DATA / "validation.jsonl")
    test = read_jsonl(DATA / "test.jsonl")
    dev_ids = set((SPLITS / "dev_ids.txt").read_text(encoding="utf-8").split())
    dev_q_all = {q["question_id"]: q for q in val if q["question_id"] in dev_ids}
    dev_c = read_jsonl(OUT / f"rerank_{a.name}_dev{suffix}.jsonl")
    test_c = read_jsonl(OUT / f"rerank_{a.name}_test{suffix}.jsonl")
    dev_q = [dev_q_all[c["question_id"]] for c in dev_c]
    tq = {q["question_id"]: q for q in test}
    test_q = [tq[c["question_id"]] for c in test_c]
    print(f"dev {len(dev_q)}개로 w 선택 → test {len(test_q)}개 채점")
    print("\n== dev: 1차 점수와 재순위화 점수 섞기 (w=0 1차만, w=1 재순위화만) ==")
    grid = {}
    for w in WS:
        grid[w] = ndcg_from_lists(dev_q, fuse_lists(dev_c, w))
        print(f"  w={w:.1f}  NDCG@3 {grid[w]['NDCG3']:.4f}  R@3 {grid[w]['R3']:.4f}  R@100 {grid[w]['R100']:.4f}")
    bw = max(WS, key=lambda w: grid[w]["NDCG3"])
    print(f"선택 (dev NDCG@3 최고): w={bw}")
    gold_seen = {u for q in val for u in q["reference_unit_ids"]}
    seen = np.array([all(u in gold_seen for u in q["reference_unit_ids"]) for q in test_q])
    print("\n== test (선택한 w 로 한 번 채점) ==")
    for lab, w in (("1차 (step6)", 0.0), ("재순위화만", 1.0), (f"선택 w={bw}", bw)):
        lists = fuse_lists(test_c, w)
        r = ndcg_from_lists(test_q, lists)
        line = f"  {lab:<14} 전체 R@3 {r['R3']:.3f} N@3 {r['NDCG3']:.3f} R@100 {r['R100']:.3f}"
        for g in sorted({q["query_type"] for q in test_q}):
            ix = [i for i, q in enumerate(test_q) if q["query_type"] == g]
            rg = ndcg_from_lists([test_q[i] for i in ix], [lists[i] for i in ix])
            line += f" | {g[:5]} N@3 {rg['NDCG3']:.3f}"
        print(line)
        for nm, m in (("seen", seen), ("unseen", ~seen)):
            ix = [i for i in range(len(test_q)) if m[i]]
            if ix:
                rg = ndcg_from_lists([test_q[i] for i in ix], [lists[i] for i in ix])
                print(f"      {nm:<7} n={len(ix)} R@3 {rg['R3']:.3f} N@3 {rg['NDCG3']:.3f}")
    final = fuse_lists(test_c, bw)
    write_jsonl(OUT / f"candidates_step9_{a.name}_test{suffix}.jsonl",
                [dict(question_id=q["question_id"], unit_ids=l) for q, l in zip(test_q, final)])
    print(f"\n저장: candidates_step9_{a.name}_test{suffix}.jsonl")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prep")
    s.add_argument("--folds", type=int, default=5)
    s.add_argument("--depth", type=int, default=50)
    s = sub.add_parser("make-tiny")
    s.add_argument("path")
    s = sub.add_parser("train")
    s.add_argument("--base", default="BAAI/bge-reranker-v2-m3")
    s.add_argument("--name", default="rr-v2m3")
    s.add_argument("--max-len", type=int, default=512)
    s.add_argument("--epochs", type=int, default=2)
    s.add_argument("--lr", type=float, default=2e-5)
    s.add_argument("--group", type=int, default=8, help="질문 1개당 정답 1 + 부정 (group-1)")
    s.add_argument("--hn-top", type=int, default=30)
    s.add_argument("--batch-queries", type=int, default=16, help="한 번 갱신에 쓰는 질문 수")
    s.add_argument("--micro", type=int, default=2, help="한 번에 올리는 질문 수 (메모리 부족하면 1)")
    s.add_argument("--top-k", type=int, default=30, help="재순위화할 1차 후보 수")
    s.add_argument("--eval-batch", type=int, default=64)
    s.add_argument("--grad-ckpt", action="store_true", default=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--smoke", action="store_true")
    s = sub.add_parser("eval")
    s.add_argument("--name", default="rr-v2m3")
    s.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    {"prep": cmd_prep, "make-tiny": cmd_make_tiny, "train": cmd_train, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
