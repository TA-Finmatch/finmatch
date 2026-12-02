import sys, numpy as np
sys.path.insert(0,'experiments')
import step5_expand as s5, step6_embed_combine as s6, step11_prior as s11, step17_strategy as s17
sys.argv=[sys.argv[0]]
D=s5.Data(); train_idx,dev_idx=s5.load_split(D); dev_qs=[D.val[i] for i in dev_idx]
tok=[D.t_val[i] for i in dev_idx]
C=s5.Components(D,train_idx,dev_qs,tok)
S0=s6.score6(C,s11.RECIPE,{"ft-C":s6.emb_cos("ft-C","validation",dev_idx)})
cand=s5.top_ranked(S0,100)
dc=s17.doc_counts(D)
names=[d['fund_name'] for d in D.corpus]
cmpm=np.array([q["query_type"]=="상품 비교 추천형" for q in dev_qs])
def run(keep, strict_name):
    rec_b,rec_n=[],[]; added_gold=0; n_multi=0; n_added=0
    for i,q in enumerate(dev_qs):
        gold={D.upos[u] for u in q["reference_unit_ids"]}
        base=list(cand[i])
        cons=sorted({k for k,r in s17.Q_RE.items() if r.search(s17.needs_text(q["question"])) and k[1] not in ("global","kr")})
        merged=base
        if len(cons)>=2:
            n_multi+=1
            head=base[:keep]; have=set(head)
            order=np.argsort(-S0[i])
            lists=[]
            for k in cons:
                r=s17.D_RE[k]
                L=[j for j in order[:1500] if j not in have and ((r.search(names[j]) is not None) if strict_name else dc[j][k]>0)][:30]
                lists.append(L)
            add=[]; seen=set(have)
            for rank in range(30):
                for L in lists:
                    if rank<len(L) and L[rank] not in seen and len(add)<100-keep:
                        add.append(L[rank]); seen.add(L[rank])
            # 남는 자리는 원래 후보 순서로 채움
            fill=[j for j in base[keep:] if j not in seen]
            merged=head+add+fill[:100-keep-len(add)]
            n_added+=len(add); added_gold+=len(set(add)&gold)
        rec_b.append(len(gold&set(base))/len(gold)); rec_n.append(len(gold&set(merged))/len(gold))
    rb,rn=np.array(rec_b),np.array(rec_n); d=rn-rb
    print(f"유지 {keep}개 + 전략별 {100-keep}개 (이름기준={strict_name}): 다중 전략 질문 {n_multi}개, 추가 {n_added}개 중 정답 {added_gold}개 | R@100 전체 {rb.mean():.4f}→{rn.mean():.4f} ({d.mean():+.4f}, SE {d.std()/np.sqrt(len(d)):.4f}) | 비교형 {rb[cmpm].mean():.4f}→{rn[cmpm].mean():.4f} ({d[cmpm].mean():+.4f})")
for keep in (90,80,70):
    for sn in (True,False):
        run(keep,sn)
