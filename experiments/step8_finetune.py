"""8단계: bge-m3 bi-encoder 파인튜닝 (GPU 서버, 예: RunPod 24GB 에서 실행).

학습: train 질문 (experiments/splits/train_ids.txt 의 5,400개) → 그 질문의 정답 상품 글 (corpus 의 search_text) 쌍.
      한 질문에 정답이 2~3개면 (질문, 정답 하나) 쌍을 따로 만든다 (약 12,000쌍).
손실: CachedMultipleNegativesRankingLoss (배치 안 다른 상품이 부정 예시 + 어려운 부정 예시 1개).
      어려운 부정 예시 = 기준선 TF-IDF 후보 상위 --hn-top 개 중 정답이 아닌 것, 정답과 같은 product_type 을 우선.
선택: 매 에폭 끝에 dev 1,000개로 임베딩 단독 NDCG@3 (corpus 3,930개 전체 검색) 을 재서 가장 높은 에폭을 쓴다.
      dev 와 test 는 학습에 쓰지 않는다 (코드에서 검사).
저장: experiments/out/embeddings/<이름>/{corpus,validation,test}.npy  (2단계와 같은 형식, 정규화된 float32)
      experiments/out/finetune_<이름>_report.json  (에폭별 dev 점수 등)
      ※ validation.npy 에는 학습에 쓴 train 질문 행도 들어 있다. dev 행만 쓰는 step6 은 문제없지만,
        validation 전체로 α 를 고르는 step3 에는 쓰지 말 것 (train 행 때문에 점수가 부풀려진다).

실행 (저장소 루트에서, GPU 서버):
    python experiments/step8_finetune.py                     # 기본: BAAI/bge-m3, 2 에폭, 이름 bge-m3-ft
    python experiments/step8_finetune.py --epochs 3 --lr 2e-5
CPU 시험 (모델 다운로드 없이 코드만 확인):
    python experiments/step8_finetune.py --make-tiny /tmp/tiny
    python experiments/step8_finetune.py --base /tmp/tiny --name tiny-ft --smoke
"""
import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluation as ev  # noqa: E402

DATA = ROOT / "data" / "processed" / "v3"
OUT = ROOT / "experiments" / "out"
SPLITS = ROOT / "experiments" / "splits"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ── 소형 모델 (스모크 테스트용) ─────────────────────────────
def make_tiny(path):
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors, trainers
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast
    texts = [d["search_text"] for d in read_jsonl(DATA / "corpus.jsonl")][:1500] + [q["question"] for q in read_jsonl(DATA / "validation.jsonl")][:1500]
    tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    tok.train_from_iterator(texts, trainers.WordPieceTrainer(vocab_size=3000, special_tokens=specials))
    tok.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
                                                       special_tokens=[("[CLS]", tok.token_to_id("[CLS]")), ("[SEP]", tok.token_to_id("[SEP]"))])
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")
    cfg = BertConfig(vocab_size=len(fast), hidden_size=64, num_hidden_layers=2, num_attention_heads=2, intermediate_size=128, max_position_embeddings=256)
    Path(path).mkdir(parents=True, exist_ok=True)
    BertModel(cfg).save_pretrained(path)
    fast.save_pretrained(path)
    print(f"소형 모델 저장: {path}")


# ── 데이터 ──────────────────────────────────────────────────
def load_data(a):
    corpus = read_jsonl(DATA / "corpus.jsonl")
    val = read_jsonl(DATA / "validation.jsonl")
    test = read_jsonl(DATA / "test.jsonl")
    train_ids = set((SPLITS / "train_ids.txt").read_text(encoding="utf-8").split())
    dev_ids = set((SPLITS / "dev_ids.txt").read_text(encoding="utf-8").split())
    test_ids = {q["question_id"] for q in test}
    val_ids = {q["question_id"] for q in val}
    # ── 누수 검사: dev 와 test 는 학습에 쓰지 않는다 ──
    assert train_ids.isdisjoint(dev_ids), "train 과 dev 가 겹친다"
    assert train_ids.isdisjoint(test_ids), "train 에 test 질문이 섞였다"
    assert train_ids <= val_ids and dev_ids <= val_ids and len(train_ids) + len(dev_ids) == len(val_ids)
    train_q = [q for q in val if q["question_id"] in train_ids]
    dev_q = [q for q in val if q["question_id"] in dev_ids]
    bad = {q["question"] for q in dev_q} | {q["question"] for q in test}
    assert all(q["question"] not in bad for q in train_q), "train 질문 글이 dev/test 질문과 똑같다"
    if getattr(a, "final", False):                       # 최종 모델: validation 6,400개 전부로 학습 (test 는 여전히 제외)
        assert not ({q["question_id"] for q in val} & test_ids), "validation 에 test 질문이 섞였다"
        assert all(q["question"] not in {t["question"] for t in test} for q in val), "validation 질문 글이 test 와 똑같다"
        train_q = list(val)
    return corpus, val, test, train_q, dev_q, train_ids, dev_ids


def mine_negatives(a, corpus, val, train_q, depth=40):
    """--mine 이름 의 임베딩 (out/embeddings/<이름>/{corpus,validation}.npy) 으로 train 질문마다 상위 depth 개 상품 (정답 포함) 을 뽑는다."""
    C = np.load(OUT / "embeddings" / a.mine / "corpus.npy")
    Qall = np.load(OUT / "embeddings" / a.mine / "validation.npy")
    pos = {q["question_id"]: i for i, q in enumerate(val)}
    uid = [d["unit_id"] for d in corpus]
    out = {}
    ids = [q["question_id"] for q in train_q]
    for s0 in range(0, len(ids), 500):
        chunk = ids[s0:s0 + 500]
        S = Qall[[pos[i] for i in chunk]] @ C.T
        top = np.argsort(-S, axis=1)[:, :depth]
        for qid, row in zip(chunk, top):
            out[qid] = [uid[j] for j in row]
    print(f"어려운 부정 예시: {a.mine} 임베딩으로 뽑은 상위 {depth}개 중 정답 아닌 것 (기준선 TF-IDF 후보와 번갈아 사용)")
    return out


def extra_pairs(a, corpus, rng, by_type):
    """코퍼스 자기지도 쌍: (상품명 → 상품 글), (속성 나열 → 상품 글). 부정 예시는 같은 유형 무작위 상품."""
    kinds = {"name": ("name",), "attr": ("attr",), "both": ("name", "attr")}[a.corpus_pairs]
    rows = []
    for d in corpus:
        for k in kinds:
            if k == "name":
                anchor = d["fund_name"]
            else:
                parts = []
                if d.get("product_type"):
                    parts.append(d["product_type"] + " 상품")
                if d.get("risk_grade"):
                    parts.append("위험등급 %s등급" % d["risk_grade"])
                if d.get("tax_type") == "유":
                    parts.append("세제 혜택")
                if d.get("maturity_type") == "만기 없음":
                    parts.append("만기 없음")
                if d.get("payment_type"):
                    parts.append(d["payment_type"])
                rng.shuffle(parts)
                anchor = ", ".join(parts[:rng.choice([2, 3, 4])]) + " 추천해줘"
            negs = []
            pool = by_type[d["product_type"]]
            while len(negs) < a.negatives:
                u = rng.choice(pool)
                if u != d["unit_id"] and u not in negs:
                    negs.append(u)
            rows.append((anchor, d["search_text"], negs))
    return rows


def build_triplets(a, corpus, train_q, val=None):
    """(질문, 정답 상품 글, 어려운 부정 상품 글...) 목록."""
    rng = random.Random(a.seed)
    text = {d["unit_id"]: d["search_text"] for d in corpus}
    ptype = {d["unit_id"]: d["product_type"] for d in corpus}
    by_type = defaultdict(list)
    for d in corpus:
        by_type[d["product_type"]].append(d["unit_id"])
    cand_path = OUT / "candidates_baseline_validation.jsonl"
    if cand_path.exists():
        cands = {r["question_id"]: r["unit_ids"] for r in read_jsonl(cand_path)}
        print(f"어려운 부정 예시: 기준선 TF-IDF 후보 상위 {a.hn_top} 중 정답 아닌 것 ({cand_path.name})")
    else:
        cands = {}
        print(f"[알림] {cand_path.name} 이 없어 같은 유형의 무작위 상품을 부정 예시로 쓴다")
    mined = mine_negatives(a, corpus, val, train_q) if getattr(a, "mine", None) else {}
    mode = getattr(a, "denoise", "none")
    drop = None
    if mode != "none":                                   # 오답 정제 (RocketQA 방식): 정답 같은 후보를 부정 예시에서 뺀다
        sys.path.insert(0, str(Path(__file__).resolve().parent / "archive"))  # 오답 정제 코드는 archive/ 에 있다
        import step21_denoise as s21
        assert not getattr(a, "final", False), "정제는 아직 train 5,400개 실험 전용이다 (--final 과 같이 쓰지 않는다)"
        rule = s21.Rule(corpus)
        ce, llm = {}, {}
        if mode == "llm":                                # 29단계: Claude 판정 (step29_llm_negatives.py) 이 drop 라벨로 본 후보
            dl = set(a.llm_drop.split(","))
            for r in read_jsonl(Path(a.llm_labels)):
                llm[(r["question_id"], r["unit_id"])] = r["label"] in dl
            print(f"LLM 판정 {len(llm)}쌍 읽음, 제외 라벨 {sorted(dl)} (판정 안 된 쌍은 그대로 둔다)")
        if mode in ("ce", "both"):
            ce = {r["question_id"]: r["scores"] for r in read_jsonl(Path(a.ce_scores))}
        stat = dict(n=0, rule=0, ce=0, llm=0, drop=0, noscore=0)

        def drop(q, u):
            stat["n"] += 1
            r = mode in ("rule", "both") and rule.suspect(q, u)
            c = False
            if mode in ("ce", "both"):
                sc = ce.get(q["question_id"], {})
                gs = [sc[g] for g in q["reference_unit_ids"] if g in sc]
                if gs and u in sc:
                    c = sc[u] >= min(gs) - a.ce_margin
                else:
                    stat["noscore"] += 1
            l = mode == "llm" and llm.get((q["question_id"], u), False)
            stat["rule"] += r; stat["ce"] += c; stat["llm"] += l; stat["drop"] += (r or c or l)
            return r or c or l
        print(f"오답 정제 모드 {mode} (CE margin {a.ce_margin})")
    rows = []
    for q in train_q:
        gold = set(q["reference_unit_ids"])
        pool = [u for u in cands.get(q["question_id"], [])[: a.hn_top] if u not in gold]
        pool_m = [u for u in mined.get(q["question_id"], [])[: a.hn_top] if u not in gold]
        if drop is not None:
            keep = lambda L: [u for u in L if not drop(q, u)]
            pool, pool_m = keep(pool), keep(pool_m)
        for g in q["reference_unit_ids"]:
            if pool_m:                                          # 번갈아: 임베딩으로 뽑은 것 / 기준선 후보
                negs_u, srcs = [], [pool_m, pool]
                for k in range(a.negatives):
                    src = srcs[k % 2]
                    same = [u for u in src if ptype[u] == ptype[g] and u not in negs_u]
                    rest = [u for u in src + pool_m + pool if u not in negs_u]
                    if not same and not rest:                   # 정제로 후보가 다 빠졌다: 같은 유형 무작위 (정답·의심 제외)
                        rest = [u for u in rng.sample(by_type[ptype[g]], min(30, len(by_type[ptype[g]]))) if u not in gold and u not in negs_u
                                and not (drop is not None and drop(q, u))] or [u for u in by_type[ptype[g]] if u not in gold and u not in negs_u][:5]
                    negs_u.append(rng.choice(same) if same else rng.choice(rest))
                negs = [text[n] for n in negs_u]
            else:
                same = [u for u in pool if ptype[u] == ptype[g]]
                options = same if len(same) >= a.negatives else pool
                if len(options) < a.negatives:                  # 후보가 모자라면 같은 유형 무작위
                    options = options + [u for u in rng.sample(by_type[ptype[g]], min(20, len(by_type[ptype[g]]))) if u not in gold
                                         and not (drop is not None and drop(q, u))]
                negs = [text[n] for n in rng.sample(options, a.negatives)]
            rows.append((q["question"], text[g], negs))
    n_q = len(rows)
    if drop is not None:
        print(f"정제: 후보 {stat['n']}개 중 제외 {stat['drop']} ({stat['drop'] / max(stat['n'], 1):.1%}; rule {stat['rule']}, ce {stat['ce']}, llm {stat['llm']}, 점수 없음 {stat['noscore']})")
    if getattr(a, "corpus_pairs", "none") != "none":
        ex = extra_pairs(a, corpus, rng, by_type)
        rows += [(x, p, [text[n] for n in ns]) for x, p, ns in ex]
        print(f"코퍼스 자기지도 쌍 {len(ex)}개 추가 ({a.corpus_pairs}): 질문 쌍 {n_q}개 + {len(ex)}개")
    rng.shuffle(rows)
    return rows


# ── 평가 (임베딩 단독, corpus 전체 검색) ────────────────────
def encode(model, texts, batch):
    return model.encode(texts, batch_size=batch, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)


def dev_score(model, corpus, dev_q, batch):
    D = encode(model, [d["search_text"] for d in corpus], batch)
    Q = encode(model, [q["question"] for q in dev_q], batch)
    S = Q @ D.T
    order = np.argsort(-S, axis=1, kind="stable")[:, :100]
    uid = [d["unit_id"] for d in corpus]
    r3, n3, r100 = [], [], []
    for q, row in zip(dev_q, order):
        top, gold = [uid[j] for j in row], set(q["reference_unit_ids"])
        r3.append(ev.recall_at_k(top, gold, 3)); n3.append(ev.ndcg_at_k(top, gold, 3)); r100.append(ev.recall_at_k(top, gold, 100))
    return {"R@3": float(np.mean(r3)), "NDCG@3": float(np.mean(n3)), "R@100": float(np.mean(r100))}


# ── 본체 ────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="BAAI/bge-m3")
    ap.add_argument("--name", default="bge-m3-ft")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=64, help="질문-상품 쌍 수 (배치 안 다른 쌍의 상품이 부정 예시)")
    ap.add_argument("--mini-batch", type=int, default=16, help="CachedMNRL 의 조각 크기 (GPU 메모리용). 메모리 오류가 나면 줄인다")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--negatives", type=int, default=1, choices=[0, 1, 2, 3, 4], help="질문마다 어려운 부정 예시 수")
    ap.add_argument("--hn-top", type=int, default=30)
    ap.add_argument("--eval-batch", type=int, default=64)
    ap.add_argument("--train-embeddings", action="store_true", help="단어 임베딩도 학습 (기본은 고정: 메모리 절약, 어휘 표류 방지)")
    ap.add_argument("--mine", default=None, metavar="이름", help="이 임베딩(out/embeddings/<이름>)의 상위 후보에서 어려운 부정 예시를 뽑는다 (기준선 후보와 번갈아)")
    ap.add_argument("--corpus-pairs", default="none", choices=["none", "name", "attr", "both"], help="코퍼스 자기지도 쌍 추가: 상품명→글, 속성 나열→글")
    ap.add_argument("--final", action="store_true", help="최종 모델: validation 6,400개 전부로 --epochs 만큼 학습 (dev 점검 없음, test 는 쓰지 않음)")
    ap.add_argument("--denoise", default="none", choices=["none", "rule", "ce", "both", "llm"], help="오답 정제: 정답 같은 후보를 부정 예시에서 뺀다 (step21_denoise.py, llm 은 step29)")
    ap.add_argument("--llm-labels", default=str(OUT / "denoise_llm.jsonl"), help="LLM 판정 파일 (denoise llm)")
    ap.add_argument("--llm-drop", default="적합", help="부정 예시에서 뺄 LLM 라벨 (쉼표로 여러 개, 예: 적합,애매)")
    ap.add_argument("--ce-scores", default=str(OUT / "denoise_ce.jsonl"), help="cross-encoder 점수 파일 (denoise ce/both)")
    ap.add_argument("--ce-margin", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="아주 작게 돌려서 코드만 확인")
    ap.add_argument("--make-tiny", metavar="PATH", help="스모크 테스트용 소형 BERT 를 만들고 끝낸다")
    a = ap.parse_args()
    if a.make_tiny:
        make_tiny(a.make_tiny)
        return

    import torch
    from datasets import Dataset
    from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments, losses
    from sentence_transformers.training_args import BatchSamplers
    from transformers import TrainerCallback

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    corpus, val, test, train_q, dev_q, train_ids, dev_ids = load_data(a)
    if a.smoke:
        train_q, dev_q = train_q[:60], dev_q[:40]
        a.batch_size, a.mini_batch, a.max_len, a.epochs = 16, 8, 64, 2
    rows = build_triplets(a, corpus, train_q, val)
    print(f"학습 질문 {len(train_q)}개 → 학습 쌍 {len(rows)}개, dev {len(dev_q)}개 (train/dev/test 겹침 검사 통과)")
    cols = {"anchor": [r[0] for r in rows], "positive": [r[1] for r in rows]}
    for i in range(a.negatives):
        cols[f"negative_{i + 1}" if a.negatives > 1 else "negative"] = [r[2][i] for r in rows]
    ds = Dataset.from_dict(cols)

    model = SentenceTransformer(a.base)
    model.max_seq_length = a.max_len
    if not a.train_embeddings:
        emb = model[0].auto_model.embeddings.word_embeddings
        emb.weight.requires_grad_(False)
    dev_dir = OUT / "finetune" / a.name
    best_dir = dev_dir / "best"
    dev_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if a.final:
        zero = {"R@3": float("nan"), "NDCG@3": float("nan"), "R@100": float("nan")}
        print("[최종 모델] validation 전부로 학습: dev 점검 없음 (dev 점수는 의미 없다)")
    else:
        zero = dev_score(model, corpus, dev_q, a.eval_batch)
        print(f"[에폭 0] 파인튜닝 전 dev 임베딩 단독: NDCG@3 {zero['NDCG@3']:.4f}  R@3 {zero['R@3']:.4f}  R@100 {zero['R@100']:.3f}  ({time.time() - t0:.0f}초)")
    history = [dict(epoch=0, **zero)]
    state = {"best": None}

    class DevEval(TrainerCallback):
        def on_epoch_end(self, args, st, control, **kw):
            t = time.time()
            s = dev_score(model, corpus, dev_q, a.eval_batch)
            ep = int(round(st.epoch))
            history.append(dict(epoch=ep, **s))
            mark = ""
            if state["best"] is None or s["NDCG@3"] > state["best"]["NDCG@3"]:
                state["best"] = dict(epoch=ep, **s)
                model.save(str(best_dir))
                mark = "  ← 최고, 저장"
            print(f"[에폭 {ep}] dev 임베딩 단독: NDCG@3 {s['NDCG@3']:.4f}  R@3 {s['R@3']:.4f}  R@100 {s['R@100']:.3f}  ({time.time() - t:.0f}초){mark}", flush=True)

    use_cuda = torch.cuda.is_available()
    bf16 = use_cuda and torch.cuda.is_bf16_supported()
    args = SentenceTransformerTrainingArguments(
        output_dir=str(dev_dir / "trainer"), num_train_epochs=a.epochs, per_device_train_batch_size=a.batch_size,
        learning_rate=a.lr, warmup_ratio=0.1, weight_decay=0.01, bf16=bf16, fp16=use_cuda and not bf16,
        batch_sampler=BatchSamplers.NO_DUPLICATES, save_strategy="no", logging_steps=10 if a.smoke else 20,
        seed=a.seed, report_to="none", use_cpu=not use_cuda, dataloader_num_workers=0)
    loss = losses.CachedMultipleNegativesRankingLoss(model, scale=20.0, mini_batch_size=a.mini_batch)
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=ds, loss=loss, callbacks=[] if a.final else [DevEval()])
    print(f"학습 시작: 에폭 {a.epochs}, 배치 {a.batch_size} (조각 {a.mini_batch}), lr {a.lr}, 최대 길이 {a.max_len}, 정밀도 {'bf16' if bf16 else 'fp16' if use_cuda else 'fp32 (CPU)'}, 장치 {'cuda' if use_cuda else 'cpu'}")
    trainer.train()
    train_secs = time.time() - t0

    if a.final:
        model.save(str(best_dir))
        state["best"] = dict(epoch=a.epochs, **{"R@3": float("nan"), "NDCG@3": float("nan"), "R@100": float("nan")})
    best = state["best"]
    print(f"\n선택: 에폭 {best['epoch']} (dev NDCG@3 {best['NDCG@3']:.4f}, 파인튜닝 전 {zero['NDCG@3']:.4f})")
    if not a.final and best["NDCG@3"] <= zero["NDCG@3"]:
        print("[주의] 어떤 에폭도 파인튜닝 전보다 dev 점수가 높지 않다. 학습률·에폭을 바꿔 볼 것")

    # ── 저장: 최고 에폭 모델로 corpus / validation / test 임베딩 ──
    best_model = SentenceTransformer(str(best_dir))
    best_model.max_seq_length = a.max_len
    emb_dir = OUT / "embeddings" / a.name
    emb_dir.mkdir(parents=True, exist_ok=True)
    for key, texts in (("corpus", [d["search_text"] for d in corpus]), ("validation", [q["question"] for q in val]), ("test", [q["question"] for q in test])):
        t = time.time()
        X = encode(best_model, texts, a.eval_batch)
        np.save(emb_dir / f"{key}.npy", X)
        print(f"  {key}: {X.shape} 저장 ({time.time() - t:.0f}초)")
    report = dict(name=a.name, base=a.base, args=vars(a), n_train_questions=len(train_q), n_pairs=len(rows), n_dev=len(dev_q),
                  history=history, best=best, zero_shot=zero, train_seconds=round(train_secs))
    (OUT / f"finetune_{a.name}_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n저장: {emb_dir}/ , out/finetune_{a.name}_report.json")
    print("맥북에서 이어서: RUNPOD.md 의 '돌아온 뒤' 순서대로 step6 / step7 실행")


if __name__ == "__main__":
    main()
