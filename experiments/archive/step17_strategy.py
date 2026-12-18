"""17단계 (CPU, dev 전용): '투자전략 일치' 특징을 LambdaMART 에 추가한다 (후보 100개와 LTR 설정은 step12 와 같다).
질문의 '현재 요구' 문장에서 개념 (월지급·배당, 지역, ESG·인프라, 자산배분, 지수, 섹터 테마, 채권 종류, 전략 스타일) 을 사전으로 찾고,
후보 상품의 이름·전략 본문에 그 개념의 근거가 있는지 점수화한다. 질문·상품 글만 쓰는 특징이라 정답 라벨은 쓰지 않는다 (누수 없음).
사용: python experiments/archive/step17_strategy.py dev
"""
import re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 최종 파이프라인 (experiments/)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import step5_expand as s5
import step6_embed_combine as s6
import step11_prior as s11
import step12_ltr as s12

# 개념: 그룹 → {개념: (질문 정규식, 상품 정규식)}
LEX = {
    "payout": {"payout": (r"월\s*(지급|배당|분배)|분배금|배당|현금\s*흐름|정기적[으로인]*\s*(수입|지급|분배|현금)|인컴", r"월\s*지급|월\s*분배|매월|분배금|분기\s*배당|배당|인컴")},
    "region": {
        "kr": (r"국내", r"국내"), "us": (r"미국", r"미국|S&P|나스닥"), "cn": (r"중국", r"중국|차이나|CSI"),
        "eu": (r"유럽|유로", r"유럽|유로"), "jp": (r"일본", r"일본"), "in": (r"인도", r"인도|코친디아"),
        "asia": (r"아시아|신흥\s*아시아", r"아시아|파퍼시픽|퍼시픽"), "em": (r"신흥|이머징", r"신흥|이머징"),
        "latam": (r"중남미|라틴", r"중남미|라틴"), "global": (r"글로벌|해외|전\s*세계|세계", r"글로벌|해외|세계|Global"),
    },
    "esg_infra": {"esg": (r"ESG|지속\s*가능|친환경|사회\s*책임|클린|환경", r"ESG|지속\s*가능|친환경|사회책임|클린|환경"), "infra": (r"인프라", r"인프라"),
                  "water": (r"수자원|물\b", r"Water|수자원")},
    "alloc": {"alloc": (r"자산\s*배분|멀티\s*에셋|분산\s*투자|포트폴리오", r"자산배분|멀티에셋|EMP|TDF|TIF|TRF|혼합|배분"),
              "target": (r"목표\s*(수익률\s*)?(달성|전환)|전환", r"목표전환|전환형|전환")},
    "index": {"index": (r"KOSPI\s*200|코스피\s*200|인덱스|지수|KRX\s*300|코스닥\s*150", r"KOSPI\s*200|코스피200|인덱스|지수|KRX300|코스닥150")},
    "sector": {"semi": (r"반도체", r"반도체"), "ai": (r"인공지능|AI\b|로봇|빅데이터|4차\s*산업|혁신", r"인공지능|AI\b|로봇|빅데이터|4차산업|혁신|Tech|테크"),
               "bio": (r"바이오|헬스|의료", r"바이오|헬스|의료"), "reit": (r"리츠|부동산", r"리츠|REIT|부동산"),
               "res": (r"원자재|천연\s*자원|에너지|원유|금광|골드", r"원자재|천연자원|에너지|원유|금광|골드|WTI"), "consumer": (r"소비|컨슈머|브랜드", r"소비|컨슈머|브랜드"),
               "smallcap": (r"중소형|강소|스몰캡|벤처|코스닥", r"중소형|강소|스몰캡|벤처|코스닥")},
    "bond": {"corp": (r"회사채", r"회사채"), "gov": (r"국공채|국채|통안채|단기\s*채", r"국공채|국채|통안|단기채"), "hy": (r"하이일드", r"하이일드"),
             "cb": (r"전환\s*사채", r"전환사채"), "ipo": (r"공모주|IPO", r"공모주|IPO")},
    "style": {"value": (r"가치|밸류", r"가치|밸류"), "growth": (r"성장\s*(주|기업|성)|그로스", r"성장|그로스"), "lev": (r"레버리지|인버스|커버드\s*콜|콜옵션|ELS|파생", r"레버리지|인버스|커버드콜|콜옵션|ELS|파생"),
              "div": (r"배당\s*주|고배당", r"배당주|고배당|배당")},
}
Q_RE = {(g, c): re.compile(q) for g, d in LEX.items() for c, (q, _) in d.items()}
D_RE = {(g, c): re.compile(dd) for g, d in LEX.items() for c, (_, dd) in d.items()}
GROUPS = list(LEX)
STRICT = "--strict" in sys.argv
NEED = re.compile(r"관심|선호|원하|원합|고려|싶|찾|추천|목표|흥미|매력|중시|중요")
PAST = re.compile(r"경험|이력|보유하고|해왔|해 왔|투자했|투자해\s*본|운용해")


def needs_text(q):
    sents = [s for s in re.split(r"(?<=[.?!])\s+", q.strip()) if s]
    sents = sents[1:] if len(sents) > 1 else sents                     # 첫 문장은 고객 소개
    keep = [s for s in sents if NEED.search(s) or not PAST.search(s)]
    return " ".join(keep) if keep else " ".join(sents)


def doc_counts(D):
    out = []
    for d in D.corpus:
        st = d["search_text"]
        i = st.find("투자전략:")
        body = st[i:] if i >= 0 else st
        if STRICT:                                              # 이름 + 투자목적 앞부분만 (상투 문구 제외)
            j = body.find("투자목적")
            body = body[j:j + 700] if j >= 0 else body[250:950]
        txt = d["fund_name"] + " " + d["fund_name"] + " " + body
        out.append({k: len(r.findall(txt)) for k, r in D_RE.items()})
    return out


def features(D, qs, cand, dc):
    n, K = cand.shape
    names = []
    cols = defaultdict(lambda: np.zeros((n, K)))
    qcon = []
    for q in qs:
        t = needs_text(q["question"])
        qcon.append({k for k, r in Q_RE.items() if r.search(t)})
    for i in range(n):
        cons = qcon[i]
        regions = {k for k in cons if k[0] == "region" and k[1] != "global"}
        for j in range(K):
            c = dc[cand[i, j]]
            sup, miss, anyc = 0.0, 0, 0
            gsup = {}
            for k in cons:
                s = min(c[k], 3) / 3.0
                sup += s; anyc += c[k] > 0; miss += c[k] == 0
                gsup[k[0]] = max(gsup.get(k[0], 0.0), s)
            cols["s_n_q"][i, j] = len(cons); cols["s_support"][i, j] = sup; cols["s_any"][i, j] = anyc; cols["s_miss"][i, j] = miss
            cols["s_ratio"][i, j] = anyc / len(cons) if cons else -1
            for g in GROUPS:
                has = any(k[0] == g for k in cons)
                cols[f"s_{g}_q"][i, j] = 1.0 if has else 0.0
                cols[f"s_{g}_sup"][i, j] = gsup.get(g, -1.0)
            doc_regions = {k for k in c if k[0] == "region" and k[1] != "global" and c[k] > 0}
            cols["s_region_overlap"][i, j] = len(regions & doc_regions) if regions else -1
            cols["s_region_conflict"][i, j] = (1.0 if doc_regions and not (regions & doc_regions) else 0.0) if regions else -1
            cols["s_doc_n_regions"][i, j] = len(doc_regions)
    names = list(cols)
    return np.stack([cols[k] for k in names], axis=2), names


def main():
    D = s5.Data(); A = s12.attr_arrays(D)
    train_idx, dev_idx = s5.load_split(D)
    dev_qs = [D.val[i] for i in dev_idx]
    tok = lambda idx: [D.t_val[i] for i in idx]
    dc = doc_counts(D)
    _, _, riskvals = s11.labels(D, [D.val[i] for i in train_idx])
    Eq = lambda rows: s6.emb_cos("ft-C", "validation", rows)

    def rows(fit, tgt):
        tq = [D.val[i] for i in tgt]
        C = s5.Components(D, fit, tq, tok(tgt))
        Yt, Yr, _ = s11.labels(D, [D.val[i] for i in fit])
        X0, y, cand, names = s12.build(D, C, tq, Eq(tgt), s11.fit_predict(tok(fit), Yt, tok(tgt)), s11.fit_predict(tok(fit), Yr, tok(tgt)), riskvals, A)
        S, snames = features(D, tq, cand, dc)
        return X0, S, y, cand, names, snames

    order = list(train_idx); np.random.RandomState(1).shuffle(order)
    X0s, Ss, ys = [], [], []
    for f, tgt in enumerate([order[i::5] for i in range(5)]):
        fit = [i for i in train_idx if i not in set(tgt)]
        X0, S, y, _, names, snames = rows(fit, tgt)
        X0s.append(X0); Ss.append(S); ys.append(y)
        print(f"  train 조각 {f + 1}/5", flush=True)
    Xt0, St, yt = np.concatenate(X0s), np.concatenate(Ss), np.concatenate(ys)
    Xd0, Sd, yd, cd, names, snames = rows(train_idx, dev_idx)
    print(f"전략 특징 {len(snames)}개 추가. 질문에서 개념이 하나라도 잡힌 dev 질문 비율: {np.mean(Sd[:, 0, snames.index('s_n_q')] > 0):.1%}")
    cmp_mask = np.array([q["query_type"] == "상품 비교 추천형" for q in dev_qs])
    base = s12.ndcg_orders(D, dev_qs, cd, Xd0[:, :, names.index("s0")])
    print(f"LTR 없음(현재 파이프라인): 전체 N@3 {base[0].mean():.4f} R@3 {base[1].mean():.4f} | 비교형({int(cmp_mask.sum())}) N@3 {base[0][cmp_mask].mean():.4f} R@3 {base[1][cmp_mask].mean():.4f}")
    PAR = dict(num_leaves=7, learning_rate=0.05, min_data_in_leaf=50, feature_fraction=0.8, lambda_l2=10.0)
    res = {}
    for label, Xt, Xd in (("LTR 기본 33개 (step12)", Xt0, Xd0), ("LTR + 전략 일치 특징", np.concatenate([Xt0, St], 2), np.concatenate([Xd0, Sd], 2))):
        for R in (300, 500):
            m = s12.fit_lgb(Xt, yt, PAR, R)
            sc = m.predict(Xd.reshape(-1, Xd.shape[2])).reshape(-1, Xd.shape[1])
            res[(label, R)] = (s12.ndcg_orders(D, dev_qs, cd, sc), sc, m)
    for R in (300, 500):
        (a, _, _), (b, _, _) = res[("LTR 기본 33개 (step12)", R)], res[("LTR + 전략 일치 특징", R)]
        for lab, r in (("LTR 기본", a), ("LTR+전략", b)):
            print(f"  라운드 {R} {lab:<8}: 전체 N@3 {r[0].mean():.4f} R@3 {r[1].mean():.4f} | 비교형 N@3 {r[0][cmp_mask].mean():.4f} R@3 {r[1][cmp_mask].mean():.4f}")
        for lab, mask in (("전체", np.ones(len(dev_qs), bool)), ("비교형", cmp_mask)):
            dN, dR = (b[0] - a[0])[mask], (b[1] - a[1])[mask]
            print(f"      전략 추가 효과 [{lab}]: N@3 {dN.mean():+.4f} (쌍체 SE {dN.std() / np.sqrt(len(dN)):.4f}), R@3 {dR.mean():+.4f} (SE {dR.std() / np.sqrt(len(dR)):.4f})")
    m = res[("LTR + 전략 일치 특징", 300)][2]
    allnames = names + snames
    imp = m.feature_importance("gain")
    print("특징 중요도 (전략 포함, 상위 12):", ", ".join(f"{allnames[i]} {imp[i] / imp.sum():.3f}" for i in np.argsort(-imp)[:12]))
    print("전략 특징 중요도 합:", f"{imp[len(names):].sum() / imp.sum():.3f}")
    # TR-00435 점검
    q0 = "TR-00435"
    qi = [q["question_id"] for q in dev_qs].index(q0) if q0 in [q["question_id"] for q in dev_qs] else None
    if qi is not None:
        gold = set(dev_qs[qi]["reference_unit_ids"])
        print(f"\n== {q0} 점검 ==\n질문 끝: …{dev_qs[qi]['question'][-260:]}")
        print("개념:", sorted({k for k, r in Q_RE.items() if r.search(needs_text(dev_qs[qi]['question']))}))
        for lab, key in (("임베딩 순위(후보 안)", "emb_rank"), ("현재 파이프라인(s0) 순위", "s0_rank")):
            r = Xd0[qi, :, names.index(key)]
            print(f"  {lab}: " + ", ".join(f"{D.corpus[D.upos[u]]['fund_name'][:22]}={int(r[list(cd[qi]).index(D.upos[u])]) + 1 if D.upos[u] in cd[qi] else '>100'}" for u in gold))
        for lab, (r, sc, _) in (("LTR 기본", res[("LTR 기본 33개 (step12)", 300)]), ("LTR+전략", res[("LTR + 전략 일치 특징", 300)])):
            rk = np.argsort(np.argsort(-sc[qi])) + 1
            print(f"  {lab} 순위: " + ", ".join(f"{D.corpus[D.upos[u]]['fund_name'][:22]}={rk[list(cd[qi]).index(D.upos[u])] if D.upos[u] in cd[qi] else '>100'}" for u in gold))
    else:
        print(f"\n{q0} 는 dev 에 없다 (train 또는 test)")
    np.savez_compressed("/tmp/step17_cache.npz", Xt0=Xt0, St=St, yt=yt, Xd0=Xd0, Sd=Sd, yd=yd, cd=cd)


if __name__ == "__main__":
    main()
