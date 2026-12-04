"""33단계 (CPU, dev 전용): 후보 상품이 "비슷한 과거 질문에서 정답이었는가" 를 후보별 특징 3개로 만들어 LambdaMART 에 추가한다.

세 설정 (후보 100개, train/dev 분할, 기존 특징 33개, truncation 30, leaves 7, 300라운드 고정, seed 0·1·2, 학습마다 LightGBM Dataset 새로 생성):
  B0  기존 특징만 (기준선 재현)
  B1  기존 + TF-IDF 질문 유사도로 만든 특징 3개
  B2  기존 + KURE-v1 (파인튜닝 안 한 원본) 질문 유사도로 만든 특징 3개
후보 A 마다:  '지원 질문' = A 가 정답 목록 (unit_id 기준) 에 있던 과거 질문
  nb_max    A 의 지원 질문 중 현재 질문과의 최대 유사도 (지원 질문 없으면 0)
  nb_top3   A 의 지원 질문 중 가장 비슷한 3개의 평균 유사도 (3개 미만이면 있는 만큼, 없으면 0)
  nb_frac20 현재 질문과 가장 가까운 과거 질문 20개 중 A 를 정답으로 가진 질문의 비율
참고 가능한 과거 질문: train 의 각 조각 (1,080개) 은 나머지 train 4,320개, dev 1,000개는 train 5,400개 (자기 질문은 항상 빠진다).
test 파일·임베딩은 읽지 않는다 (DevData 가 test 를 건너뛴다).
출력: 표준출력 요약 + out/step33_results.json (seed별·질문별 NDCG@3 등).
사용:  python experiments/archive/step33_neighbor_feats.py
"""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 최종 파이프라인 (experiments/)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import step5_expand as s5  # noqa: E402
import step6_embed_combine as s6  # noqa: E402
import step11_prior as s11  # noqa: E402
import step12_ltr as s12  # noqa: E402
import step32_ltr_objective as s32  # noqa: E402
import tfidf as tf  # noqa: E402
import kiwi_tokenizer as kt  # noqa: E402

OUT = s5.OUT
NB = "kure-v1"
KNN = 20


class DevData(s5.Data):
    """s5.Data 와 같지만 test.jsonl 을 열지 않는다 (test 질문은 빈 목록)."""

    def __init__(self):
        self.corpus = tf.read_jsonl(s5.DATA / "corpus.jsonl")
        self.val = tf.read_jsonl(s5.DATA / "validation.jsonl")
        self.test, self.t_test = [], []
        self.unit_ids = [d["unit_id"] for d in self.corpus]
        self.upos = {u: i for i, u in enumerate(self.unit_ids)}
        self.doc_type_idx = np.array([s5.TYPES.index(d["product_type"]) for d in self.corpus])
        self.t_corpus = kt.tokenize_all([d["search_text"] for d in self.corpus], cache_dir=tf.CACHE_DIR, name="corpus")
        self.t_val = kt.tokenize_all([q["question"] for q in self.val], cache_dir=tf.CACHE_DIR, name="validation")
        self.t_val_needs = kt.tokenize_all([s5.drop_first_sentence(q["question"]) for q in self.val], cache_dir=s5.CACHE, name="validation_needs")


def neighbor_feats(D, S, support, cand):
    """S: (대상 질문, 지원 질문) 유사도. support: D.val 위치 목록. cand: (대상, 100) 코퍼스 위치."""
    gold = {}
    for c, i in enumerate(support):
        for u in D.val[i]["reference_unit_ids"]:
            gold.setdefault(D.upos[u], []).append(c)
    gold = {k: np.array(v) for k, v in gold.items()}
    knn = np.argpartition(-S, KNN, axis=1)[:, :KNN]
    out = np.zeros((len(cand), cand.shape[1], 3), np.float32); has = np.zeros(cand.shape, bool)
    for r in range(len(cand)):
        nb = set(knn[r].tolist())
        for k, u in enumerate(cand[r]):
            g = gold.get(u)
            if g is None:
                continue
            has[r, k] = True
            s = np.sort(S[r, g])[::-1]
            out[r, k] = (s[0], s[:3].mean(), sum(1 for c in g if c in nb) / KNN)
    return out, has


def main():
    D = DevData(); A = s12.attr_arrays(D)
    train_idx, dev_idx = s5.load_split(D)
    dev_qs = [D.val[i] for i in dev_idx]
    # 질문 유사도 두 종류 (전체 validation 질문 × 전체 validation 질문; 필요한 칸만 뽑아 쓴다)
    Qk = np.load(OUT / "embeddings" / NB / "validation.npy").astype(np.float32); Qk /= np.linalg.norm(Qk, axis=1, keepdims=True)
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(analyzer=lambda x: x, sublinear_tf=True, min_df=2).fit([D.t_val[i] for i in train_idx])
    Qt = vec.transform(D.t_val)                                     # L2 정규화됨
    sim = {"B1": lambda tg, sp: (Qt[tg] @ Qt[sp].T).toarray().astype(np.float32),
           "B2": lambda tg, sp: Qk[tg] @ Qk[sp].T}
    tok = lambda idx: [D.t_val[i] for i in idx]
    Yt, Yr, riskvals = s11.labels(D, [D.val[i] for i in train_idx])
    Cd = s5.Components(D, train_idx, dev_qs, tok(dev_idx))
    Pt_d = s11.fit_predict(tok(train_idx), Yt, tok(dev_idx)); Pr_d = s11.fit_predict(tok(train_idx), Yr, tok(dev_idx))
    Xd, yd, cd, names = s12.build(D, Cd, dev_qs, s6.emb_cos("ft-C", "validation", dev_idx), Pt_d, Pr_d, riskvals, A)
    Nd = {k: neighbor_feats(D, f(dev_idx, train_idx), train_idx, cd) for k, f in sim.items()}
    order = list(train_idx); np.random.RandomState(1).shuffle(order)
    Xs, ys, Ns = [], [], {"B1": [], "B2": []}
    for f in range(5):
        tgt = order[f::5]; fit = [i for i in train_idx if i not in set(tgt)]
        tq = [D.val[i] for i in tgt]
        C = s5.Components(D, fit, tq, tok(tgt))
        Yt_f, Yr_f, _ = s11.labels(D, [D.val[i] for i in fit])
        P1 = s11.fit_predict(tok(fit), Yt_f, tok(tgt)); P2 = s11.fit_predict(tok(fit), Yr_f, tok(tgt))
        X, y, c, _ = s12.build(D, C, tq, s6.emb_cos("ft-C", "validation", tgt), P1, P2, riskvals, A)
        Xs.append(X); ys.append(y)
        for k, fn in sim.items():
            Ns[k].append(neighbor_feats(D, fn(tgt, fit), fit, c)[0])
        print(f"  조각 {f + 1}/5", flush=True)
    Xt = np.concatenate(Xs); yt = np.concatenate(ys); Nt = {k: np.concatenate(v) for k, v in Ns.items()}

    # 지원 질문 보유율 (정답 후보는 y 로 마스크)
    for k in ("B1", "B2"):
        has = Nd[k][1]
        print(f"[{k}] dev 후보 중 지원 질문이 있는 비율 {has.mean():.3f}, 정답 후보 중 {has[yd == 1].mean():.3f}")
    dev_gold_seen = np.array([any(D.upos[u] in {D.upos[g] for i in train_idx for g in D.val[i]["reference_unit_ids"]} for u in q["reference_unit_ids"]) for q in dev_qs]) if False else None
    seen_units = {u for i in train_idx for u in D.val[i]["reference_unit_ids"]}
    g_seen = np.array([[u in seen_units for u in q["reference_unit_ids"]] for q in dev_qs], dtype=object)
    all_seen = np.array([all(x) for x in g_seen]); any_seen = np.array([any(x) for x in g_seen])
    print(f"dev 질문 중 정답이 전부 train 에 등장한 적 있는 질문 {all_seen.sum()}개, 하나라도 있는 {any_seen.sum()}개, 하나도 없는 {(~any_seen).sum()}개")

    sets = {"B0": (Xt, Xd), "B1": (np.concatenate([Xt, Nt["B1"]], 2), np.concatenate([Xd, Nd["B1"][0]], 2)),
            "B2": (np.concatenate([Xt, Nt["B2"]], 2), np.concatenate([Xd, Nd["B2"][0]], 2))}
    nq = len(dev_qs); res = {}; scores = {}
    for name, (Xa, Xb) in sets.items():
        sc_list, n_list, r_list = [], [], []
        for sd in s32.SEEDS:
            m = s32.train(Xa, yt, {}, sd)
            sc = m.predict(Xb.reshape(-1, Xb.shape[2])).reshape(-1, Xb.shape[1])
            r = s12.ndcg_orders(D, dev_qs, cd, sc); sc_list.append(sc); n_list.append(r[0]); r_list.append(r[1])
        scores[name] = sc_list; res[name] = dict(ndcg3_seed=[x.tolist() for x in n_list], r3_seed=[x.tolist() for x in r_list])
        print(f"{name} N@3 {np.mean([x.mean() for x in n_list]):.4f} (seed별 {', '.join(f'{x.mean():.4f}' for x in n_list)})  R@3 {np.mean([x.mean() for x in r_list]):.4f}", flush=True)
    rng = np.random.default_rng(0)
    pq = {k: np.mean(v["ndcg3_seed"], 0) for k, v in res.items()}

    def boot(d):
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        return f"{d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]"
    print("\n질문별 짝지은 차이 (seed 평균 NDCG@3, 부트스트랩 95%)")
    for a, b in (("B1", "B0"), ("B2", "B0"), ("B2", "B1")):
        sd_diff = [np.mean(res[a]["ndcg3_seed"][s]) - np.mean(res[b]["ndcg3_seed"][s]) for s in range(3)]
        d = pq[a] - pq[b]
        print(f"  {a}−{b}: {boot(d)}  좋아진 {(d > 0).sum()} 나빠진 {(d < 0).sum()}  | seed별 평균 차이 {', '.join(f'{x:+.4f}' for x in sd_diff)}")
    qt = np.array([q["query_type"] for q in dev_qs])
    print("\n질문 유형별 NDCG@3 (B0 / B1 / B2)")
    for t in sorted(set(qt)):
        m = qt == t
        print(f"  {t:<14} n={m.sum():>3}  {pq['B0'][m].mean():.4f} / {pq['B1'][m].mean():.4f} / {pq['B2'][m].mean():.4f}   B2−B0 {boot((pq['B2'] - pq['B0'])[m])}")
    print("\n정답 상품의 train 등장 여부별 NDCG@3 (B0 / B1 / B2)")
    for nm, m in (("정답 전부 등장", all_seen), ("일부만/하나도 없음", ~all_seen)):
        if m.sum():
            print(f"  {nm:<16} n={m.sum():>3}  {pq['B0'][m].mean():.4f} / {pq['B1'][m].mean():.4f} / {pq['B2'][m].mean():.4f}   B2−B0 {boot((pq['B2'] - pq['B0'])[m])}")
    # 순위 변화: B0 에서 정답이 4~20위 → B2 에서 1~3위 (seed 별 평균 건수)
    def ranks(sc):
        return np.argsort(np.argsort(-sc, 1, kind="stable"), 1)
    up, down = [], []
    for s in range(3):
        r0, r2 = ranks(scores["B0"][s]), ranks(scores["B2"][s])
        g = yd == 1
        up.append(int((g & (r0 >= 3) & (r0 < 20) & (r2 < 3)).sum())); down.append(int((g & (r0 < 3) & (r2 >= 3)).sum()))
    print(f"\n정답 후보 순위 변화 (B0→B2, seed별 평균): 4~20위에서 상위 3개로 올라옴 {np.mean(up):.1f}건 {up}, 상위 3개에서 밀려남 {np.mean(down):.1f}건 {down}")
    res["pairs"] = {k: pq[k].tolist() for k in pq}; res["question_ids"] = [q["question_id"] for q in dev_qs]
    (OUT / "step33_results.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
