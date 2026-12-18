"""RAG 1단계: 검색. 질문 → 후보 100개 → LambdaMART 재순위 → 상위 k개 상품.

실험 코드 (experiments/step5, 6, 11, 12) 를 그대로 불러 쓴다. 점수식과 특징은 12단계 final 과 같다.
  1단계 점수 = rownorm(TF-IDF(Kiwi 1~3-gram) + 질문 확장) + 4 × minmax(임베딩 코사인) + 1 × 유형 일치
  → 상위 100개 → 특징 33개 → LambdaMART (experiments/out/models/ltr_<emb>.txt)
질문 확장 · 상품 인기 · 상품유형/위험등급 분류기는 학습 질문 6,400개 전부로 만든다.

질문 종류
  * 새 질문 (글만): 저장한 임베딩 모델 (experiments/out/models/<emb>) 로 바로 임베딩한다.
  * 평가 질문 (test.jsonl 의 question_id): 받아 둔 임베딩 (embeddings/<emb>/test.npy) 을 쓴다.
  * 학습 질문 (validation.jsonl 의 question_id): 그 질문을 확장 재료에서 빼고 검색한다.
    다만 임베딩 모델과 LambdaMART 가 이 질문으로 학습했으므로 결과가 실제보다 좋게 나온다 (지시문 점검용).
"""
import ctypes
import json
import sys
from pathlib import Path

import numpy as np

try:                                    # 이 맥의 .venv lightgbm 은 libomp 를 못 찾아서 conda 것을 먼저 올린다
    ctypes.CDLL("/opt/miniconda3/lib/libomp.dylib", mode=ctypes.RTLD_GLOBAL)
except OSError:
    pass
import lightgbm as lgb  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import step5_expand as s5  # noqa: E402
import step11_prior as s11  # noqa: E402
import step12_ltr as s12  # noqa: E402
import kiwi_tokenizer as kt  # noqa: E402  (step5 가 경로를 넣어 둔다)

MODELS = ROOT / "experiments" / "out" / "models"
EMB_DIR = ROOT / "experiments" / "out" / "embeddings"
DEFAULT_EMB = "ft-final-C2"
RISK_LABEL = {1: "매우 높은 위험", 2: "높은 위험", 3: "다소 높은 위험", 4: "보통 위험", 5: "낮은 위험", 6: "매우 낮은 위험"}


SAME_FIELDS = ("fund_id", "account_type", "restriction_kind", "product_type", "investment_type", "risk_grade",
               "protected_type", "maturity_type", "tax_type", "payment_type", "liquidity_conditions", "loss_rate", "strategy")


def same_key(p):
    """클래스 이름 말고는 사용자에게 보이는 조건이 모두 같은 상품끼리 같은 값.
    같은 펀드라도 일반/연금 계좌, 세제혜택 등이 다르면 다른 상품으로 둔다 (펀드 1,051개 중 860개는 계좌 구분이 다른 유닛을 가진다)."""
    return tuple(json.dumps(p.get(f), ensure_ascii=False) for f in SAME_FIELDS)


def _bigram(t):
    return t + [a + "_" + b for a, b in zip(t, t[1:])]


class Prior:
    """step11_prior.fit_predict 와 같은 분류기 (질문 TF-IDF 1~2-gram → 레이블별 로지스틱 회귀). 한 번만 학습해 둔다."""

    def __init__(self, tok_fit, Y, C=10.0):
        self.vec = TfidfVectorizer(analyzer=_bigram, sublinear_tf=True, min_df=2)
        X = self.vec.fit_transform(tok_fit)
        self.models = [LogisticRegression(C=C, max_iter=2000).fit(X, Y[:, k]) if Y[:, k].sum() else None
                       for k in range(Y.shape[1])]

    def predict(self, toks):
        Xt = self.vec.transform(toks)
        P = np.zeros((Xt.shape[0], len(self.models)))
        for k, m in enumerate(self.models):
            if m is not None:
                P[:, k] = m.predict_proba(Xt)[:, 1]
        return P


class CachedComponents(s5.Components):
    """s5.Components 와 같은 점수를 내되, 질문과 상관없는 부분 (상품 글 TF-IDF, 질문 확장 TF-IDF, 상품별 학습 질문 목록) 은
    Retriever 가 처음에 한 번 만든 것을 그대로 쓴다. 확장 재료가 학습 질문 6,400개 전부일 때만 쓴다."""

    def __init__(self, base, tgt_qs, tgt_tokens):
        self.D, self.fit_idx, self.tgt_qs, self.tgt_tokens = base.D, base.fit_idx, tgt_qs, tgt_tokens
        tgt_ids = {q["question_id"] for q in tgt_qs}
        assert base.fit_ids.isdisjoint(tgt_ids), "목표 질문이 확장/kNN 재료에 섞였다 (누수)"
        self.fit_ids, self.tgt_ids, self.unit_qs = base.fit_ids, tgt_ids, base.unit_qs
        self._vec, self._X, self._Xt, self._fusion = base._vec, base._X, base._Xt, base._fusion
        self._c = {}

    def orig(self, cfg_name="base"):
        if cfg_name != "base":
            return super().orig(cfg_name)
        return self.get(("orig", "base"), lambda: (self._vec.transform(self.tgt_tokens) @ self._Xt).toarray().astype(np.float32))

    def fusion(self, src):
        if src not in self._fusion:
            return super().fusion(src)
        vec, X = self._fusion[src]
        return self.get(("fusion", src), lambda: (vec.transform(self.tgt_tokens) @ X).toarray().astype(np.float32))


class FitCache:
    """학습 질문 전부를 확장 재료로 쓸 때의 질문 무관 재료를 한 번만 만든다 (s5.Components 와 같은 방식)."""

    def __init__(self, D, fit_idx, fusion_srcs=("needs",)):
        c = s5.Components(D, fit_idx, [], [])                      # 상품 글 TF-IDF 와 상품별 학습 질문 목록
        self.D, self.fit_idx, self.fit_ids, self.unit_qs = D, c.fit_idx, c.fit_ids, c.unit_qs
        self._vec, self._X = c._vec, c._X
        self._Xt = c._X.T.tocsr()                                  # s5 는 질문마다 전치한다: 미리 바꿔 둔다
        self._fusion = {}
        for src in fusion_srcs:
            tk = c._src_tokens(src)
            docs = [[tk[i] for i in self.unit_qs.get(j, [])] for j in range(len(D.corpus))]
            vec = s5.make_vec(s5.CFG)
            self._fusion[src] = (vec, vec.fit_transform(docs).T.tocsr())


class Retriever:
    def __init__(self, emb=DEFAULT_EMB, device=None, verbose=True):
        log = print if verbose else (lambda *a, **k: None)
        self.emb, self.device = emb, device
        self.D = D = s5.Data()                                  # corpus, 질문, Kiwi 토큰 (캐시)
        self.A = s12.attr_arrays(D)
        self.allv = list(range(len(D.val)))
        Yt, Yr, self.riskvals = s11.labels(D, D.val)
        tok_all = [D.t_val[i] for i in self.allv]
        self.prior_t, self.prior_r = Prior(tok_all, Yt), Prior(tok_all, Yr)
        meta = json.loads((MODELS / f"ltr_{emb}_meta.json").read_text(encoding="utf-8"))
        self.features = meta["features"]
        self.ltr = lgb.Booster(model_file=str(MODELS / f"ltr_{emb}.txt"))
        self.E_corpus = np.load(EMB_DIR / emb / "corpus.npy")
        self.E_test = np.load(EMB_DIR / emb / "test.npy")
        self.E_val = np.load(EMB_DIR / emb / "validation.npy")
        self.test_pos = {q["question_id"]: i for i, q in enumerate(D.test)}
        self.val_pos = {q["question_id"]: i for i, q in enumerate(D.val)}
        self.fit_cache = FitCache(D, self.allv)                 # 질문과 상관없는 TF-IDF·질문 확장 재료 (한 번만)
        self._encoder = None
        log(f"[검색] 준비 완료: 상품 {len(D.corpus)}개, 학습 질문 {len(D.val)}개, 임베딩 {emb}, LambdaMART 특징 {len(self.features)}개")

    # ── 질문 준비 ─────────────────────────────────────────────
    def encoder(self):
        if self._encoder is None:
            import torch
            from sentence_transformers import SentenceTransformer
            dev = self.device or ("mps" if torch.backends.mps.is_available() else "cpu")
            self._encoder = SentenceTransformer(str(MODELS / self.emb), device=dev)
            self._encoder.max_seq_length = 512                 # 학습 때와 같은 입력 한도
        return self._encoder

    def resolve(self, item):
        """item: 질문 글 (str) 또는 question_id (str, test/validation 에 있는 것) 또는 {'question': ...} dict.
        반환: (질문 dict, 토큰, 임베딩 또는 None, 종류)"""
        D = self.D
        if isinstance(item, str) and item in self.test_pos:
            i = self.test_pos[item]
            return D.test[i], D.t_test[i], self.E_test[i], "평가 질문"
        if isinstance(item, str) and item in self.val_pos:
            i = self.val_pos[item]
            return D.val[i], D.t_val[i], self.E_val[i], "학습 질문"
        text = item if isinstance(item, str) else item["question"]
        q = dict(question_id=(item.get("question_id") if isinstance(item, dict) else None) or "NEW", question=text,
                 reference_unit_ids=(item.get("reference_unit_ids", []) if isinstance(item, dict) else []))
        return q, kt.tokenize(text), None, "새 질문"

    # ── 검색 ─────────────────────────────────────────────────
    def search(self, items, k=3, n_cand=100, group_same=True):
        """items: 질문 여러 개 (resolve 참고).
        group_same: 클래스만 다른 같은 조건 상품을 하나로 묶고 다음 상품으로 k개를 채운다 (묶인 유닛은 members).
        반환: 질문마다 dict(question, kind, top=[상품 k개], candidates=[LambdaMART 순서 unit_id 100개])."""
        D = self.D
        rs = [self.resolve(x) for x in items]
        qs = []
        for j, (q, _, _, _) in enumerate(rs):
            q = dict(q); q["question_id"] = f"{q['question_id']}#{j}" if q["question_id"] == "NEW" else q["question_id"]
            q.setdefault("reference_unit_ids", [])
            qs.append(q)
        toks = [r[1] for r in rs]
        need = [j for j, r in enumerate(rs) if r[2] is None]
        Q = np.zeros((len(rs), self.E_corpus.shape[1]), np.float32)
        for j, r in enumerate(rs):
            if r[2] is not None:
                Q[j] = r[2]
        if need:
            Q[need] = self.encoder().encode([qs[j]["question"] for j in need], normalize_embeddings=True,
                                            convert_to_numpy=True, show_progress_bar=False)
        tgt_ids = {q["question_id"] for q in qs}
        fit = [i for i in self.allv if D.val[i]["question_id"] not in tgt_ids]   # 학습 질문을 넣으면 그 질문은 재료에서 뺀다
        if len(fit) == len(self.allv):
            C = CachedComponents(self.fit_cache, qs, toks)          # 보통: 만들어 둔 재료를 그대로 쓴다
        else:
            C = s5.Components(D, fit, qs, toks)                     # 학습 질문이 섞이면 그 질문을 뺀 재료를 새로 만든다
        Pt, Pr = self.prior_t.predict(toks), self.prior_r.predict(toks)
        X, _, cand, names = s12.build(D, C, qs, (Q @ self.E_corpus.T).astype(np.float32), Pt, Pr, self.riskvals, self.A, K=n_cand)
        assert names == self.features, "특징 순서가 저장한 LambdaMART 와 다르다"
        sc = self.ltr.predict(X.reshape(-1, X.shape[2])).reshape(len(qs), -1)
        s0 = X[:, :, names.index("s0")]
        out = []
        for j, (q, r) in enumerate(zip(qs, rs)):
            o = np.argsort(-sc[j], kind="stable")
            top, seen = [], {}
            for c in o:
                u = int(cand[j, c])
                p = D.corpus[u]
                key = same_key(p) if group_same else u
                if key in seen:                                  # 클래스만 다른 같은 조건 상품: 앞 항목에 묶는다
                    seen[key]["members"].append(D.unit_ids[u])
                    seen[key]["classes"] += [x for x in p.get("class_list") or [] if x not in seen[key]["classes"]]
                    continue
                if len(top) == k:
                    continue                                     # k개를 채운 뒤에도 같은 조건 상품은 계속 묶는다
                item = dict(rank=len(top) + 1, unit_id=D.unit_ids[u], ltr_score=round(float(sc[j, c]), 4),
                            stage1_rank=int(c) + 1, stage1_score=round(float(s0[j, c]), 4), product=p,
                            members=[D.unit_ids[u]], classes=list(p.get("class_list") or []))
                seen[key] = item
                top.append(item)
            out.append(dict(question_id=r[0].get("question_id", "NEW"), question=q["question"], kind=r[3],
                            reference_unit_ids=r[0].get("reference_unit_ids", []), top=top,
                            candidates=[D.unit_ids[int(cand[j, c])] for c in o]))
        return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="검색만 실행: 질문 글 또는 question_id")
    ap.add_argument("items", nargs="+")
    ap.add_argument("-k", type=int, default=3)
    a = ap.parse_args()
    R = Retriever()
    for res in R.search(a.items, k=a.k):
        print(f"\n[{res['kind']}] {res['question'][:80]}...")
        for t in res["top"]:
            p = t["product"]
            print(f"  {t['rank']}. {t['unit_id']} {p['fund_name']} ({p['product_type']}, {p['risk_grade']}등급)  LTR {t['ltr_score']} / 1단계 {t['stage1_rank']}위")
        if res["reference_unit_ids"]:
            print("  정답:", res["reference_unit_ids"])
