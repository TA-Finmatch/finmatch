"""RAG 4단계: 답변 검증과 후처리.

검증 (기록용, 고객 화면에는 나오지 않는다)
1. 상품 ID: 답변 속 ID 가 검색된 상품 안에 있는지. 없으면 그 항목을 지우고 기록한다 (없는 상품 만들어내기 방지).
2. 발췌: excerpt 가 그 상품의 투자전략 글에 실제로 있는지 (공백·기호를 무시한 부분 문자열). 없으면 화면에서 뺀다.
3. 고객 문장에 상품 ID (U + 숫자 5자리) 가 남아 있으면 지우거나 '이 상품' 으로 바꾸고 기록한다 (strip_ids_text).
후처리
4. 상품명·클래스·속성 한 줄은 데이터에서 채운다 (모델이 쓴 이름을 쓰지 않는다).
5. 위험 안내 문구를 붙인다. 추천 상품에 1~2등급이 있으면 한 줄을 더한다.
render() 는 고객 화면용 글, render_check() 는 개발자용 검증 요약.
"""
import re

from context import RISK_LABEL, spec_line

RISK_NOTICE = ("이 답변은 검색된 상품 정보만으로 만든 참고용 안내이며 투자 권유가 아닙니다. "
               "펀드는 예금자보호법에 따라 보호되지 않는 실적배당상품으로, 운용 결과에 따라 원금 손실이 생길 수 있습니다. "
               "가입 전에 투자설명서와 집합투자규약을 확인하고, 판매회사에서 본인의 투자 성향에 맞는지 상담을 받으세요.")
HIGH_RISK_NOTICE = "추천 상품 중 위험등급 {grades} 상품이 있어요. 가격 변동이 크고 손실 가능성이 높으니 감당할 수 있는 금액인지 확인하세요."
_ID = r"(?<![A-Za-z0-9])U\d{5}(?!\d)"             # 한글이 바로 붙어도 잡는다 (\b 는 한글을 글자로 봐서 놓쳤다). U123456 처럼 긴 번호는 아니다
ID_RE = re.compile(r"\s*\(?\[?" + _ID + r"\]?\)?")  # 찾기용. 밖에서 ID_RE.sub("", s) 로 쓰면 예전처럼 지우기만 한다
_BRACKET_RE = re.compile(r"(\s*)(?:\(\s*\[?" + _ID + r"\]?\s*\)|\[\s*" + _ID + r"\s*\])")
# ID 뒤 조사. 띄어 썼으면 붙이고, '상품' 의 받침에 맞게 고친다 ('U00002는' → '이 상품은'). '이' 는 '이 상품' 과 헷갈려 뺐다
_PARTICLE = r"(?:\s*(은|는|가|을|를|의|도|와|과|에|에서|으로|로|보다|만)(?![가-힣]))?"
_JOSA = {"는": "은", "가": "이", "를": "을", "와": "과", "로": "으로"}
_NOUN_ID_RE = re.compile(r"상품\s*" + _ID + _PARTICLE)
_ID_NOUN_RE = re.compile(_ID + r"(?:\s+이)?\s*(?=상품)")
_BARE_RE = re.compile(_ID + _PARTICLE)


def _bracket(m):
    prev = m.string[:m.start()].rstrip()[-1:]
    nxt = m.string[m.end():m.end() + 1]
    if (prev and prev not in ".!?") or not re.match(r"[가-힣]", nxt):
        return ""                                   # '상품(U00003)은' 처럼 덧붙인 괄호는 앞 공백과 함께 지운다
    return m.group(1) + "이 상품"                    # '[U00003]은 …' 처럼 괄호가 주어 자리면 바꾼다


def strip_ids_text(text):
    """고객 문장에서 상품 ID 를 없앤다. 괄호 속 ID 는 지우고, '상품U00003' 은 '상품', 'U00003 상품' 은 '이 상품',
    그 밖의 ID 는 '이 상품' 으로 바꿔 뒤 조사를 살린다 ('U00003은' → '이 상품은')."""
    if not text:
        return text
    text = _BRACKET_RE.sub(_bracket, text)
    text = _NOUN_ID_RE.sub(lambda m: "상품" + _JOSA.get(m.group(1), m.group(1) or ""), text)
    text = _ID_NOUN_RE.sub("이 ", text)
    return _BARE_RE.sub(lambda m: "이 상품" + _JOSA.get(m.group(1), m.group(1) or ""), text)


def _norm(s):
    return re.sub(r"[\s\W_]+", "", s or "")


def _strip_ids(text, rep, where):
    if text and ID_RE.search(text):
        rep["ids_in_text"].append(where)
        return strip_ids_text(text).strip()
    return text


def verify(answer, top):
    """answer: generate 가 파싱한 JSON. top: 검색된 상품 목록. 반환: (정리한 답변, 검증 보고)."""
    by_id = {t["unit_id"]: t for t in top}
    for t in top:                                   # 묶인 클래스 유닛 ID 로 답해도 대표 항목으로 받는다
        for m in t.get("members", []):
            by_id.setdefault(m, t)
    rep = dict(unknown_ids=[], excerpt_total=0, excerpt_found=0, excerpt_missing=[], ids_in_text=[], ok=True)
    if answer is None:
        rep["ok"] = False
        return None, rep
    a = dict(answer)
    recs = []
    for r in a.get("recommendations", []):
        pid = r.get("product_id", "").strip()
        if pid not in by_id:
            rep["unknown_ids"].append(pid)
            continue
        t = by_id[pid]
        p = t["product"]
        ex = (r.get("excerpt") or "").strip().strip('"“”')
        ok = False
        if ex:
            rep["excerpt_total"] += 1
            ok = bool(_norm(ex)) and _norm(ex) in _norm(p.get("strategy"))
            rep["excerpt_found"] += ok
            if not ok:
                rep["excerpt_missing"].append(dict(product_id=t["unit_id"], excerpt=ex))
        recs.append(dict(
            product_id=t["unit_id"], members=t.get("members", [t["unit_id"]]), product_name=p["fund_name"],
            classes=t.get("classes", []), risk_grade=p.get("risk_grade"), spec=spec_line(p),
            reasons=[_strip_ids(x, rep, f"{t['unit_id']} reasons") for x in r.get("reasons", [])],
            excerpt=ex if ok else "", excerpt_given=ex,
            caution=_strip_ids(r.get("caution", ""), rep, f"{t['unit_id']} caution")))
    a["recommendations"] = recs
    nrec = []
    for r in a.get("not_recommended", []):
        pid = r.get("product_id", "").strip()
        if pid in by_id:
            nrec.append(dict(r, product_id=by_id[pid]["unit_id"], product_name=by_id[pid]["product"]["fund_name"]))
        else:
            rep["unknown_ids"].append(pid)
    a["not_recommended"] = nrec
    a["headline"] = _strip_ids(a.get("headline", ""), rep, "headline")
    a["common_cautions"] = [_strip_ids(x, rep, "common_cautions") for x in a.get("common_cautions", [])]
    mentioned = {r["product_id"] for r in recs} | {r["product_id"] for r in nrec}
    rep["not_mentioned"] = [t["unit_id"] for t in top if t["unit_id"] not in mentioned]
    if a.get("has_suitable") and not recs:
        a["has_suitable"] = False                   # 추천이 전부 지워졌으면 '맞는 상품 없음' 으로
    if not recs:
        a["common_cautions"] = []                   # 추천이 없으면 고객이 보지 않은 상품의 주의점이 섞이지 않게 비운다
    rep["ok"] = not rep["unknown_ids"]
    notices = [RISK_NOTICE]
    high = sorted({r["risk_grade"] for r in recs if r.get("risk_grade") in (1, 2)})
    if high:
        notices.append(HIGH_RISK_NOTICE.format(grades=", ".join(f"{g}등급({RISK_LABEL[g]})" for g in high)))
    a["risk_notice"] = notices
    return a, rep


def render(a):
    """고객 화면용 글."""
    if a is None:
        return "죄송해요, 지금은 답변을 만들지 못했어요. 잠시 뒤 다시 시도해 주세요."
    lines = [a.get("headline", "").strip(), ""]
    if a.get("recommendations"):
        for i, r in enumerate(a["recommendations"], 1):
            cls = f" ({' / '.join(r['classes'])} 클래스)" if len(r["classes"]) > 1 else ""
            lines.append(f"{i}. {r['product_name']}{cls}")
            lines.append(f"   {r['spec']}")
            lines += [f"   - {x}" for x in r["reasons"] if x]
            if r["excerpt"]:
                lines.append(f"   - 상품 설명 발췌: \"{r['excerpt']}\"")
            if r["caution"]:
                lines.append(f"   - 확인할 점: {r['caution']}")
            lines.append("")
    elif not a.get("headline", "").strip():          # headline 이 이미 '없다' 고 말하면 같은 문장을 반복하지 않는다
        lines += ["찾아본 상품 중에는 말씀하신 조건에 맞는 상품이 없었어요.", ""]
    for c in a.get("common_cautions", []):
        if c:
            lines.append(f"※ {c}")
    lines += [f"※ {n}" for n in a.get("risk_notice", [])]
    return "\n".join(lines).strip()


def render_check(a, rep, top):
    """개발자용: 상품 ID, 묶인 클래스, 제외 이유, 검증 결과."""
    lines = []
    for t in top:
        mem = f" (묶음 {', '.join(t['members'])})" if len(t.get("members", [])) > 1 else ""
        lines.append(f"  검색 {t['rank']}위 [{t['unit_id']}]{mem} {t['product']['fund_name']}")
    if a:
        lines.append("  추천: " + (", ".join(r["product_id"] for r in a["recommendations"]) or "없음"))
        for r in a.get("not_recommended", []):
            lines.append(f"  제외 [{r['product_id']}]: {r['reason']}")
    lines.append(f"  검증: 없는 상품 ID {rep['unknown_ids'] or 0}, 발췌 확인 {rep['excerpt_found']}/{rep['excerpt_total']}, "
                 f"고객 문장 속 ID 제거 {len(rep['ids_in_text'])}건")
    for m in rep["excerpt_missing"]:
        lines.append(f"    상품 글에 없는 발췌 [{m['product_id']}]: {m['excerpt']}")
    return "\n".join(lines)
