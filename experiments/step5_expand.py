"""5단계: 학습 질문 활용 (문서 확장 + kNN) 과 4단계 유형 부스트 결합.

validation.jsonl 6,400개 질문 (정답이 붙은 학습 폴더 질문) 을 train (~5,400) 과 dev (1,000) 로 나눠서,
train 질문의 정답 정보를 검색에 쓴다. test (801) 는 마지막에 한 번만 본다.

방법
  기준선       : corpus 에만 fit 한 TF-IDF N-gram (1단계 기준선)
  문서 확장    : 어떤 상품을 정답으로 가진 train 질문들의 글을 그 상품에 붙인다.
    append     : 상품 글 뒤에 train 질문 글을 이어 붙여 한 TF-IDF 로 다시 만든다 (repeat 번 반복해서 가중)
    fusion     : 확장 글만으로 따로 TF-IDF 를 만들고 점수 = 기존 점수 + λ × 확장 점수 (필드 가중치 λ)
    source     : full = 질문 전체, needs = 첫 문장 (나이·자산 소개) 을 뺀 나머지
  kNN          : 질문과 가장 비슷한 train 질문 k 개를 찾아 그 정답 상품에 유사도^p 로 투표
  유형 부스트  : 4단계 (질문에서 뽑은 상품유형 × β) 를 더한다
  train 에서 한 번도 정답이 아니었던 상품은 확장이 없다 (기존 점수만 쓴다).

사용 (저장소 루트에서)
    python3 experiments/step5_expand.py split     # train/dev 분할 파일 생성 (experiments/splits/)
    python3 experiments/step5_expand.py dev       # dev 에서 모든 설정 비교, dev NDCG@3 로 선택 → out/step5_chosen.json
    python3 experiments/step5_expand.py final     # 선택된 설정으로 test 를 한 번만 채점 (6,400개 전체로 확장을 다시 만든다)

설정 선택은 dev NDCG@3 (전체) 만으로 한다. dev 가 1,000개라 점수의 표준오차가 크다 (유형별은 약 ±0.015). 차이가 오차보다 작으면 우열로 읽지 않는다.
"""
import argparse
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(ROOT / "retrieval" / "common"))
sys.path.insert(0, str(ROOT / "retrieval" / "tfidf"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluation as ev  # noqa: E402
import kiwi_tokenizer as kt  # noqa: E402
import tfidf as tf  # noqa: E402
from step2_embeddings import update_log, write_jsonl  # noqa: E402
from step4_types import TYPES, TYPE_MAP  # noqa: E402
from step4_candidates import CFG, type_matrix, top_ranked  # noqa: E402

DATA = ROOT / "data" / "processed" / "v3"
OUT = ROOT / "experiments" / "out"
SPLITS = ROOT / "experiments" / "splits"
CACHE = ROOT / "scratch" / "cache" / "tokens"
PROPOSAL_CFG = dict(ngram=[1, 1], sublinear=False, max_df=0.5, min_df=2)
STEP4 = dict(beta=2.0, use_tiers=True, outside=0.5)            # 4단계에서 고른 값 (규칙 v2)
N_DEV, SEED = 1000, 0
CMP = "상품 비교 추천형"


# ── 분할 ────────────────────────────────────────────────────
def cmd_split():
    val = tf.read_jsonl(DATA / "validation.jsonl")
    rng = random.Random(SEED)
    by_type = defaultdict(list)
    for q in val:
        by_type[q["query_type"]].append(q["question_id"])
    dev = []
    for t, ids in sorted(by_type.items()):
        ids = sorted(ids)
        rng.shuffle(ids)
        dev += ids[: round(N_DEV * len(ids) / len(val))]
    dev = sorted(dev)
    train = sorted(q["question_id"] for q in val if q["question_id"] not in set(dev))
    SPLITS.mkdir(parents=True, exist_ok=True)
    (SPLITS / "dev_ids.txt").write_text("\n".join(dev) + "\n", encoding="utf-8")
    (SPLITS / "train_ids.txt").write_text("\n".join(train) + "\n", encoding="utf-8")
    cnt = defaultdict(lambda: [0, 0])
    qt = {q["question_id"]: q["query_type"] for q in val}
    for i in dev: cnt[qt[i]][0] += 1
    for i in train: cnt[qt[i]][1] += 1
    print(f"train {len(train)}, dev {len(dev)} (시드 {SEED}, 질문 유형별 층화)")
    for t, (d, tr) in sorted(cnt.items()):
        print(f"  {t}: dev {d}, train {tr}")


# ── 토큰 · 벡터화 ───────────────────────────────────────────
def seg_analyzer(lo, hi):
    """doc 은 낱말 목록이거나 '낱말 목록의 목록' (조각들). n-gram 은 조각 안에서만 만든다."""
    def analyze(doc):
        segs = [doc] if doc and isinstance(doc[0], str) else doc
        out = []
        for toks in segs:
            for n in range(lo, hi + 1):
                out.extend(" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1))
        return out
    return analyze


def make_vec(cfg):
    return TfidfVectorizer(analyzer=seg_analyzer(*cfg["ngram"]), sublinear_tf=cfg["sublinear"],
                           max_df=cfg["max_df"], min_df=cfg["min_df"])


def drop_first_sentence(text):
    parts = re.split(r"(?<=[.?!])\s+", text.strip())
    return " ".join(parts[1:]) if len(parts) > 1 else text


class Data:
    def __init__(self):
        self.corpus = tf.read_jsonl(DATA / "corpus.jsonl")
        self.val = tf.read_jsonl(DATA / "validation.jsonl")
        self.test = tf.read_jsonl(DATA / "test.jsonl")
        self.unit_ids = [d["unit_id"] for d in self.corpus]
        self.upos = {u: i for i, u in enumerate(self.unit_ids)}
        self.doc_type_idx = np.array([TYPES.index(d["product_type"]) for d in self.corpus])
        toks = tf.get_tokens(self.corpus, self.val, self.test)       # 공통 Kiwi 토큰화 (캐시)
        self.t_corpus, self.t_val, self.t_test = toks["corpus"], toks["validation"], toks["test"]
        self.t_val_needs = kt.tokenize_all([drop_first_sentence(q["question"]) for q in self.val],
                                           cache_dir=CACHE, name="validation_needs")


# ── 점수 성분 ───────────────────────────────────────────────
class Components:
    """fit_idx (validation 의 위치 목록) 의 질문으로 확장을 만들고, 목표 질문 (tgt) 의 점수 성분을 계산한다.
    성분은 처음 요청할 때 계산해서 보관한다."""

    def __init__(self, D, fit_idx, tgt_qs, tgt_tokens, tgt_is_val_idx=None):
        self.D, self.fit_idx, self.tgt_qs, self.tgt_tokens = D, list(fit_idx), tgt_qs, tgt_tokens
        # ── 누수 막기: 확장·kNN 재료는 fit 질문뿐이고 목표 질문과 겹치면 안 된다 ──
        fit_ids = {D.val[i]["question_id"] for i in self.fit_idx}
        tgt_ids = {q["question_id"] for q in tgt_qs}
        assert fit_ids.isdisjoint(tgt_ids), "목표 질문이 확장/kNN 재료에 섞였다 (누수)"
        fit_texts = {D.val[i]["question"] for i in self.fit_idx}
        self.n_dup_text = sum(q["question"] in fit_texts for q in tgt_qs)
        self.fit_ids, self.tgt_ids = fit_ids, tgt_ids
        # unit → fit 질문 위치
        self.unit_qs = defaultdict(list)
        for i in self.fit_idx:
            for u in D.val[i]["reference_unit_ids"]:
                self.unit_qs[D.upos[u]].append(i)
        self._c = {}
        vec = tf.make_vectorizer(CFG)
        self._X = vec.fit_transform(D.t_corpus)
        self._vec = vec

    def seen_rate(self):
        gold = [D_u for q in self.tgt_qs for D_u in q["reference_unit_ids"]]
        seen = sum(self.D.upos[u] in self.unit_qs for u in gold)
        return seen / len(gold)

    def get(self, key, fn):
        if key not in self._c:
            self._c[key] = fn()
        return self._c[key]

    def orig(self, cfg_name="base"):
        def f():
            if cfg_name == "base":
                vec, X = self._vec, self._X
            else:
                vec = tf.make_vectorizer(PROPOSAL_CFG)
                X = vec.fit_transform(self.D.t_corpus)
            return (vec.transform(self.tgt_tokens) @ X.T.tocsr()).toarray().astype(np.float32)
        return self.get(("orig", cfg_name), f)

    def _src_tokens(self, src):
        return self.D.t_val if src == "full" else self.D.t_val_needs

    def append(self, src, repeat):
        def f():
            tk = self._src_tokens(src)
            docs = []
            for j in range(len(self.D.corpus)):
                segs = [self.D.t_corpus[j]] + [tk[i] for i in self.unit_qs.get(j, [])] * repeat
                docs.append(segs)
            vec = make_vec(CFG)
            X = vec.fit_transform(docs)
            return (vec.transform([self.tgt_tokens[k] for k in range(len(self.tgt_tokens))]) @ X.T.tocsr()).toarray().astype(np.float32)
        return self.get(("append", src, repeat), f)

    def fusion(self, src):
        def f():
            tk = self._src_tokens(src)
            docs = [[tk[i] for i in self.unit_qs.get(j, [])] for j in range(len(self.D.corpus))]
            vec = make_vec(CFG)
            X = vec.fit_transform(docs)
            return (vec.transform(self.tgt_tokens) @ X.T.tocsr()).toarray().astype(np.float32)
        return self.get(("fusion", src), f)

    def knn(self, k, p):
        def f():
            fit_tok = [self.D.t_val[i] for i in self.fit_idx]
            vec = tf.make_vectorizer(CFG)
            Qf = vec.fit_transform(fit_tok)
            sim = (vec.transform(self.tgt_tokens) @ Qf.T.tocsr()).toarray().astype(np.float32)
            rows, cols = [], []
            for r, i in enumerate(self.fit_idx):
                for u in self.D.val[i]["reference_unit_ids"]:
                    rows.append(r); cols.append(self.D.upos[u])
            G = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(self.fit_idx), len(self.D.corpus)))
            kk = min(k, sim.shape[1])
            idx = np.argpartition(-sim, kk - 1, axis=1)[:, :kk]
            W = np.zeros_like(sim)
            np.put_along_axis(W, idx, np.take_along_axis(sim, idx, axis=1) ** p, axis=1)
            return (sparse.csr_matrix(W) @ G).toarray().astype(np.float32)
        return self.get(("knn", k, p), f)

    def types(self, use_tiers=True, outside=0.5):
        return self.get(("types", use_tiers, outside),
                        lambda: type_matrix(self.tgt_qs, self.D.doc_type_idx, outside, use_tiers)[1])


def rownorm(S):
    m = S.max(axis=1, keepdims=True)
    return S / np.where(m > 0, m, 1.0)


def score(C, r):
    """recipe r → (n, 3930) 점수. 기존/확장 점수를 합치고 질문별 최고점으로 나눈 뒤 유형 가중을 더한다.
    r: base ('orig'|'proposal'|'append'), src, repeat, lam (fusion), exp_src, k, p, gamma (kNN), beta (유형)"""
    base = r.get("base", "orig")
    if base == "orig":
        S = C.orig("base").copy()
    elif base == "proposal":
        S = C.orig("proposal").copy()
    else:
        S = C.append(r["src"], r.get("repeat", 1)).copy()
    if r.get("lam", 0):
        S += r["lam"] * C.fusion(r["exp_src"])
    S = rownorm(S)
    if r.get("gamma", 0):
        S = S + r["gamma"] * rownorm(C.knn(r["k"], r["p"]))
    if r.get("knn_only"):
        S = rownorm(C.knn(r["k"], r["p"])) + 1e-6 * rownorm(C.orig("base"))     # kNN 점수 단독 (동점은 TF-IDF 로)
    if r.get("beta", 0):
        S = S + r["beta"] * C.types(r.get("use_tiers", True), r.get("outside", 0.5))
    return S


# ── 평가 ────────────────────────────────────────────────────
def evaluate_scores(D, qs, S):
    order = top_ranked(S, 100)
    rows = defaultdict(lambda: defaultdict(list))
    for q, row in zip(qs, order):
        top = [D.unit_ids[j] for j in row]
        gold = set(q["reference_unit_ids"])
        for g in ("전체", q["query_type"]):
            rows[g]["R@3"].append(ev.recall_at_k(top, gold, 3))
            rows[g]["NDCG@3"].append(ev.ndcg_at_k(top, gold, 3))
            rows[g]["R@100"].append(ev.recall_at_k(top, gold, 100))
    res = {g: {"n": len(d["R@3"]), **{k: float(np.mean(v)) for k, v in d.items()},
               "se_NDCG@3": float(np.std(d["NDCG@3"]) / np.sqrt(len(d["NDCG@3"])))} for g, d in rows.items()}
    return res, order, {k: np.array(v) for k, v in rows["전체"].items()}


def fmt(res, base=None):
    groups = ["전체"] + sorted(g for g in res if g != "전체")
    out = []
    for g in groups:
        r = res[g]
        d = "" if base is None else f" ({r['NDCG@3'] - base[g]['NDCG@3']:+.4f})"
        out.append(f"{g[:5]} R@3 {r['R@3']:.3f} N@3 {r['NDCG@3']:.3f}{d} R@100 {r['R@100']:.3f}")
    return " | ".join(out)


def seen_mask(C, qs):
    """질문마다 정답이 전부 확장 재료에 나온 상품이면 True (확장이 닿을 수 있음)."""
    return np.array([all(C.D.upos[u] in C.unit_qs for u in q["reference_unit_ids"]) for q in qs])


def subset_report(C, D, qs, scores_by_name):
    m = seen_mask(C, qs)
    n_exp = len(C.unit_qs)
    print(f"  확장이 붙은 상품 {n_exp}개 / {len(D.corpus)}개 ({n_exp / len(D.corpus):.1%})")
    print(f"  정답이 전부 확장 재료에 나온 질문 {int(m.sum())}개, 정답 중 하나 이상이 재료에 없는 질문 {int((~m).sum())}개")
    for label, sel in (("정답 전부 본 상품(seen)", m), ("정답에 못 본 상품 포함(unseen)", ~m)):
        if sel.sum() == 0:
            continue
        print(f"  [{label}, n={int(sel.sum())}]")
        for name, S in scores_by_name.items():
            _, _, per = evaluate_scores(D, qs, S)
            print(f"    {name:<22} R@3 {per['R@3'][sel].mean():.3f}  NDCG@3 {per['NDCG@3'][sel].mean():.3f}  R@100 {per['R@100'][sel].mean():.3f}")


def load_split(D):
    dev_ids = set((SPLITS / "dev_ids.txt").read_text(encoding="utf-8").split())
    train_ids = set((SPLITS / "train_ids.txt").read_text(encoding="utf-8").split())
    assert dev_ids.isdisjoint(train_ids) and len(dev_ids) + len(train_ids) == len(D.val)
    dev_idx = [i for i, q in enumerate(D.val) if q["question_id"] in dev_ids]
    train_idx = [i for i, q in enumerate(D.val) if q["question_id"] in train_ids]
    return train_idx, dev_idx


# ── dev ─────────────────────────────────────────────────────
def cmd_dev():
    D = Data()
    train_idx, dev_idx = load_split(D)
    dev_qs = [D.val[i] for i in dev_idx]
    C = Components(D, train_idx, dev_qs, [D.t_val[i] for i in dev_idx])
    print(f"train {len(train_idx)}, dev {len(dev_idx)}. 확장 재료는 train 질문뿐 (누수 검사 통과), dev 와 글이 똑같은 train 질문 {C.n_dup_text}개")
    print(f"dev 정답 상품 중 train 정답에도 나온 비율 (확장이 닿을 수 있는 상한): {C.seen_rate():.1%}, "
          f"train 에서 정답이 한 번도 안 된 상품 {sum(j not in C.unit_qs for j in range(len(D.corpus)))}개 / {len(D.corpus)}")

    results = []       # (name, recipe, res)

    def run(name, r, verbose=True):
        res, order, per = evaluate_scores(D, dev_qs, score(C, r))
        results.append((name, r, res))
        return res

    t0 = time.time()
    # (2) 같은 dev 로 다시 채점하는 세 줄
    base = run("baseline", dict(base="orig"))
    prop = run("proposal (1-gram)", dict(base="proposal"))
    s4 = run("step4 (유형 부스트)", dict(base="orig", beta=STEP4["beta"], outside=STEP4["outside"]))
    print("\n== dev 에서 다시 채점 (같은 1,000개) ==")
    print("  proposal :", fmt(prop, base)); print("  baseline :", fmt(base)); print("  step4    :", fmt(s4, base))
    print(f"  (dev 전체 NDCG@3 표준오차 약 ±{base['전체']['se_NDCG@3']:.3f})")

    # (3) 문서 확장
    for src in ("full", "needs"):
        for rep in (1, 2):
            run(f"append src={src} repeat={rep}", dict(base="append", src=src, repeat=rep))
        for lam in (0.25, 0.5, 1.0, 2.0, 4.0):
            run(f"fusion src={src} λ={lam}", dict(base="orig", lam=lam, exp_src=src))
    # (4) kNN
    for k in (10, 30, 100):
        for p in (1, 3):
            run(f"knn-only k={k} p={p}", dict(knn_only=True, k=k, p=p))
            for g in (0.1, 0.25, 0.5, 1.0, 2.0):
                run(f"orig+knn k={k} p={p} γ={g}", dict(base="orig", k=k, p=p, gamma=g))
    print(f"\n[{time.time() - t0:.0f}초] 확장/kNN 설정 {len(results) - 3}개 평가 완료")

    def best_of(prefix):
        c = [(n, r, res) for n, r, res in results if n.startswith(prefix)]
        return max(c, key=lambda x: x[2]["전체"]["NDCG@3"])

    print("\n== 계열별 최고 (dev NDCG@3 기준, 괄호는 baseline 대비) ==")
    fam = {}
    for prefix in ("append", "fusion", "knn-only", "orig+knn"):
        n, r, res = best_of(prefix)
        fam[prefix] = (n, r, res)
        print(f"  {n}: {fmt(res, base)}")

    # (5) 최고 확장 + 최고 kNN + 유형 부스트
    exp_best = max([fam["append"], fam["fusion"]], key=lambda x: x[2]["전체"]["NDCG@3"])
    knn_best = fam["orig+knn"]
    combos = []
    for beta in (0.0, 0.5, 1.0, 2.0, 5.0):
        combos.append((f"{exp_best[0]}  β={beta}", dict(exp_best[1], beta=beta)))
        for gamma in (0.1, 0.25, 0.5):          # 확장과 kNN 은 같은 train 정보를 두 번 쓰므로 γ 를 결합 상태에서 다시 탐색
            combos.append((f"{exp_best[0]} +knn(k={knn_best[1]['k']},p={knn_best[1]['p']},γ={gamma}) β={beta}",
                           dict(exp_best[1], k=knn_best[1]["k"], p=knn_best[1]["p"], gamma=gamma, beta=beta)))
    for name, r in combos:
        run("combo " + name, r)
    print("\n== (5) 최고 확장 {} 에 유형 부스트 / kNN 결합 ==".format(exp_best[0]))
    for n, r, res in [x for x in results if x[0].startswith("combo")]:
        print(f"  {n[6:]:<60} N@3 {res['전체']['NDCG@3']:.4f}  R@3 {res['전체']['R@3']:.4f}  비교형 R@3 {res[CMP]['R@3']:.3f} R@100 {res[CMP]['R@100']:.3f}")

    # 선택: 모든 설정 중 dev 전체 NDCG@3 최고
    name, r, res = max(results, key=lambda x: x[2]["전체"]["NDCG@3"])
    # 단순한 설정으로 같은 점수면 앞에 있는 것 (baseline 이 먼저 들어 있다)
    print(f"\n선택 (dev 전체 NDCG@3 최고): {name}")
    print("  기준선 → 선택:\n  " + fmt(res, base).replace(" | ", "\n  "))
    print("\n== dev 를 확장이 닿는 질문 / 못 닿는 질문으로 나눠 본 점수 (확장 효과가 본 상품에서 오는지 확인) ==")
    subset_report(C, D, dev_qs, {"baseline": score(C, dict(base="orig")),
                                 "step4": score(C, dict(base="orig", beta=STEP4["beta"], outside=STEP4["outside"])),
                                 "선택 설정": score(C, r)})
    se = res["전체"]["se_NDCG@3"]
    print(f"  전체 NDCG@3 {base['전체']['NDCG@3']:.4f} → {res['전체']['NDCG@3']:.4f} (표준오차 약 ±{se:.3f}).")

    (OUT / "step5_chosen.json").write_text(json.dumps(dict(name=name, recipe=r, dev=res, baseline_dev=base), ensure_ascii=False, indent=2), encoding="utf-8")
    rows = []
    for n, rr, rs in results:
        for g, v in rs.items():
            rows.append((n, g, v["n"], v["R@3"], v["NDCG@3"], v["R@100"]))
    import csv
    with open(OUT / "step5_dev_results.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["config", "group", "n", "R@3", "NDCG@3", "R@100"]); w.writerows(rows)

    for lab, rs, note in (("dev:baseline", base, "dev 1,000 (시드 0)"), ("dev:step4", s4, "dev 1,000, β=2 유형 부스트"),
                          (f"dev:step5 {name}", res, "dev 1,000, 학습 질문 5,400 활용")):
        update_log(lab, "TF-IDF N-gram 기반 (dev 1,000개 분할)", rs, note, changed="5단계 학습 질문 활용")
    # 선택 설정의 dev 후보 저장
    S = score(C, r)
    order = top_ranked(S, 100)
    write_jsonl(OUT / "candidates_expansion_dev.jsonl",
                [dict(question_id=q["question_id"], unit_ids=[D.unit_ids[j] for j in o], scores=[round(float(S[i, j]), 6) for j in o])
                 for i, (q, o) in enumerate(zip(dev_qs, order))])
    print("\n저장: out/step5_chosen.json, step5_dev_results.csv, candidates_expansion_dev.jsonl, experiment_log.csv (dev: 행 3개)")
    print("다음: python3 experiments/step5_expand.py final   (test 를 한 번만 채점)")


# ── final (test 한 번) ──────────────────────────────────────
def cmd_final():
    chosen = json.loads((OUT / "step5_chosen.json").read_text(encoding="utf-8"))
    name, r = chosen["name"], chosen["recipe"]
    D = Data()
    all_idx = list(range(len(D.val)))
    C = Components(D, all_idx, D.test, D.t_test)           # 확장·kNN 재료 = validation 6,400개 전부, 목표 = test
    assert not ({q["question_id"] for q in D.test} & C.fit_ids)
    print(f"test {len(D.test)}개. 확장은 validation 6,400개 전부로 다시 만들었다 (dev 만이 아님). 선택 설정: {name}")
    print(f"test 정답 상품 중 확장이 닿는 비율: {C.seen_rate():.1%}, test 와 글이 같은 학습 질문 {C.n_dup_text}개")
    base, _, _ = evaluate_scores(D, D.test, score(C, dict(base="orig")))
    prop, _, _ = evaluate_scores(D, D.test, score(C, dict(base="proposal")))
    s4, _, _ = evaluate_scores(D, D.test, score(C, dict(base="orig", beta=STEP4["beta"], outside=STEP4["outside"])))
    res, order, _ = evaluate_scores(D, D.test, score(C, r))
    print("\n== test (한 번만 채점) ==")
    print("  proposal :", fmt(prop, base)); print("  baseline :", fmt(base)); print("  step4    :", fmt(s4, base)); print("  step5    :", fmt(res, base))
    print("\n== test 를 확장이 닿는 질문 / 못 닿는 질문으로 나눠 본 점수 ==")
    subset_report(C, D, D.test, {"baseline": score(C, dict(base="orig")),
                                 "step4": score(C, dict(base="orig", beta=STEP4["beta"], outside=STEP4["outside"])),
                                 "선택 설정": score(C, r)})
    S = score(C, r)
    write_jsonl(OUT / "candidates_expansion_test.jsonl",
                [dict(question_id=q["question_id"], unit_ids=[D.unit_ids[j] for j in o], scores=[round(float(S[i, j]), 6) for j in o])
                 for i, (q, o) in enumerate(zip(D.test, order))])
    write_jsonl(OUT / "top3_expansion_test.jsonl",
                [dict(question_id=q["question_id"], retrieved_unit_ids=[D.unit_ids[j] for j in o[:3]]) for q, o in zip(D.test, order)])
    for lab, rs in (("test:baseline", base), ("test:step4", s4), (f"test:step5 {name}", res)):
        update_log(lab, "test 801개 (확장은 validation 6,400개 전부로 fit)", rs, "test 1회", changed="5단계 최종 (test)")
    print("\n저장: candidates_expansion_test.jsonl, experiment_log.csv (test: 행 3개)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["split", "dev", "final"])
    {"split": cmd_split, "dev": cmd_dev, "final": cmd_final}[ap.parse_args().cmd]()
