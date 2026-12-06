"""RAG 4단계: 답변 검증과 후처리.

검증 (기록용, 고객 화면에는 나오지 않는다)
1. 상품 ID: 답변 속 ID 가 검색된 상품 안에 있는지. 없으면 그 항목을 지우고 기록한다 (없는 상품 만들어내기 방지).
2. 발췌: excerpt 가 그 상품의 투자전략 글에 실제로 있는지 (공백·기호를 무시한 부분 문자열). 없으면 화면에서 뺀다.
3. 고객 문장에 상품 ID (U + 숫자 5자리) 가 남아 있으면 지우거나 바꾸고 기록한다 (strip_ids_text).
   그 추천 자기 ID 는 '이 상품', 검색된 다른 상품 ID 는 그 상품의 표시 이름 (상품명 + 클래스), 검색되지 않은 ID 는 '이 상품'.
   headline · common_cautions 는 한 상품에 딸리지 않아서 아는 ID 를 모두 표시 이름으로 바꾼다.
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
# ID 뒤 조사. 띄어 썼으면 붙이고, 앞말 받침에 맞게 고친다 ('U00002는' → '이 상품은').
# '이' 는 ID 에 바로 붙었을 때만 조사로 본다. 띄어 쓴 '이' 는 'U00003 이 상품' 의 '이' 와 헷갈린다.
_JOSA_WORDS = r"은|는|가|을|를|의|도|와|과|에|에서|으로|로|보다|만|(?<!\s)이"
_P_PLAIN = r"(?P<p>" + _JOSA_WORDS + r")(?![가-힣])"
# 상품명을 넣을 때는 더 넓게 본다. 받침에 따라 꼴이 바뀌는 조사 뒤에 다른 조사가 붙은 것 ('과는' · '로도') 은 앞 조사만 맞춘다.
# '이나 · 이랑 · 이에요' 도 맞춘다. 인자 없는 호출은 예전 결과를 지키려고 _P_PLAIN 만 쓴다 ('U00017와는' → '이 상품와는').
_P_NAMED = (r"(?P<p>(?:" + _JOSA_WORDS + r"|(?<!\s)(?:이나|나|이랑|랑|이에요|예요))(?![가-힣])"
            r"|(?<!\s)(?:으로|로|과|와)(?=[가-힣]))")       # 뒤에 한글이 이어져도 조사로 보는 것은 이 넷만 ('나눠' 같은 낱말과 헷갈리지 않게)


def _rules(P, named):
    """ID 를 찾는 규칙들. P 는 뒤 조사 꼴, named 는 상품명을 넣는 호출인지."""
    part = r"(?:\s*" + P + ")?"
    demo = r"(?P<demo>(?<![가-힣])이\s+)?" if named else ""   # '이 상품U00017' 의 '이 '. 이름으로 바꿀 때 같이 지운다
    return dict(
        # 괄호 속 ID. 괄호에 바로 붙은 조사까지 잡는다
        bracket=re.compile(r"(?P<sp>\s*)(?:\(\s*\[?(?P<id>" + _ID + r")\]?\s*\)|\[\s*(?P<id2>" + _ID + r")\s*\])(?:" + P + ")?"),
        noun_id=re.compile(demo + r"상품\s*(?P<id>" + _ID + ")" + part),                      # '상품U00003'
        # 다른 상품 ID 뒤의 '상품' 은 상품명과 겹쳐 지운다 ('U00017 상품은' → '<상품명>은'). '상품군' 처럼 낱말이 이어지면 건드리지 않는다
        id_noun_name=re.compile(r"(?P<id>" + _ID + r")(?:\s+이)?\s*상품(?:\s*" + P + r"|(?![가-힣]))"),
        id_noun=re.compile(r"(?P<id>" + _ID + r")(?:\s+이)?\s*(?=상품)"),                    # 'U00003 상품'
        bare=re.compile(r"(?P<id>" + _ID + ")" + part),
    )


_RULES = _rules(_P_PLAIN, False)                    # 인자 없는 호출 (모든 ID → '이 상품')
_RULES_NAMED = _rules(_P_NAMED, True)              # 상품명을 넣는 호출

# 이름을 소리 내어 읽을 때 끝소리. 상품명은 '(주식)' 같은 괄호나 'A' · 'C-e' · '2' 같은 꼬리로 끝날 수 있다.
_CLOSERS = " )]）］」』】"                            # 끝의 닫는 괄호 · 공백은 건너뛰고 그 앞 글자로 본다 ('(주식)' → '식')
_DIGIT_CODA = {"1": "ㄹ", "3": "ㅇ", "6": "ㅇ", "7": "ㄹ", "8": "ㄹ", "0": "ㅇ"}  # 'ㅇ' = ㄹ 이 아닌 받침 (삼 · 육 · 영)
# 숫자는 한국어로 읽는다 (일 이 삼 사 오 육 칠 팔 구). 2 · 4 · 5 · 9 는 받침이 없다.
# 0 은 혼자면 '영', 앞에 숫자가 있으면 '십 · 백 · 천 · 만' 이라 어느 쪽이든 ㄹ 이 아닌 받침이다.
_LATIN_CODA = {"L": "ㄹ", "R": "ㄹ", "M": "ㅇ", "N": "ㅇ"}                        # 엘 · 알 · 엠 · 엔
# 영문은 글자 이름으로 읽는다 (엘 · 알 · 엠 · 엔 만 받침, 에이 · 비 · 씨 · 이 … 나머지는 모음으로 끝난다).
# 'Fund' 처럼 낱말이면 실제 읽는 소리와 다를 수 있다. 클래스 글자 ('A' · 'C-e') 나 '(H)' 같은 표시를 생각해 글자 이름으로 둔다.
# 그 밖의 글자 (기호 · 한자 등) 는 판단하기 어렵다. '+ 플러스', '% 퍼센트' 처럼 모음으로 끝나게 읽는 기호가 많아 받침 없는 꼴을 쓴다.
_PAIR_LIST = [("은", "는"), ("이", "가"), ("을", "를"), ("과", "와"), ("이나", "나"), ("이랑", "랑"), ("이에요", "예요")]  # (받침 뒤, 모음 뒤)
_PAIRS = {x: pair for pair in _PAIR_LIST for x in pair}


def _coda(word):
    """word 를 읽을 때 마지막 받침. 없으면 '', ㄹ 받침이면 'ㄹ', 그 밖의 받침은 대표로 'ㅇ' (조사 고르기엔 이 셋이면 된다)."""
    s = word.rstrip(_CLOSERS)
    c = s[-1:] or "가"
    if "가" <= c <= "힣":
        j = (ord(c) - 0xAC00) % 28
        return "" if j == 0 else ("ㄹ" if j == 8 else "ㅇ")   # 8 = ㄹ 받침. 나머지 받침은 구분할 필요가 없다
    if c in "0123456789":
        return _DIGIT_CODA.get(c, "")
    if c.isascii() and c.isalpha():
        return _LATIN_CODA.get(c.upper(), "")
    return ""


def _josa(word, p):
    """조사 p 를 word 끝소리에 맞춘다. 으로/로 는 ㄹ 받침 뒤도 '로'. 짝이 없는 조사 (의 · 도 · 에 …) 는 그대로."""
    if not p:
        return ""
    coda = _coda(word)
    if p in ("으로", "로"):
        return "으로" if coda and coda != "ㄹ" else "로"
    if p in _PAIRS:
        return _PAIRS[p][0 if coda else 1]          # 은/는 · 이/가 · 을/를 · 과/와 · 이나/나 · 이랑/랑 · 이에요/예요
    return p


def _name_of(uid, names, self_ids):
    """다른 검색 상품의 ID 면 그 상품명, 아니면 None (자기 ID · 검색되지 않은 ID 는 '이 상품' 으로 둔다)."""
    if names is None or uid in self_ids:
        return None
    return (names.get(uid) or "").strip() or None


def strip_ids_text(text, names=None, self_ids=()):
    """고객 문장에서 상품 ID 를 없앤다.

    names (ID → 상품명) 를 주지 않으면 모든 ID 를 '이 상품' 쪽으로 바꾼다: 괄호 속 ID 는 지우고, '상품U00003' 은 '상품',
    'U00003 상품' 은 '이 상품', 그 밖의 ID 는 '이 상품' 으로 바꿔 뒤 조사를 살린다 ('U00003은' → '이 상품은').
    names 를 주면 self_ids 에 없는 아는 ID 를 상품명으로 바꾸고 조사를 상품명 끝소리에 맞춘다
    ('U00017이' → '<상품명>가'). self_ids 에 있거나 names 에 없는 ID 는 위와 같이 '이 상품' 이다.
    """
    if not text:
        return text
    named = names is not None
    R = _RULES_NAMED if named else _RULES

    def bracket(m):
        uid, p = m.group("id") or m.group("id2"), m.group("p") or ""
        prev = m.string[:m.start()].rstrip()[-1:]
        nxt = p[:1] or m.string[m.end():m.end() + 1]
        if (prev and prev not in ".!?") or not re.match(r"[가-힣]", nxt):
            return p                                # '상품(U00003)은' 처럼 덧붙인 괄호는 앞 공백과 함께 지운다
        if not named:
            return m.group("sp") + "이 상품" + p    # 예전 그대로 (조사를 맞추지 않아 '[U00003]는' → '이 상품는')
        w = _name_of(uid, names, self_ids) or "이 상품"
        return m.group("sp") + w + _josa(w, p)      # '[U00003]은 …' 처럼 괄호가 주어 자리면 바꾼다

    def noun_id(m):                                 # '상품U00017은': 다른 상품이면 '(이) 상품' 자리에 상품명
        w = _name_of(m.group("id"), names, self_ids)
        if not w:
            w = (m.groupdict().get("demo") or "") + "상품"   # 인자 없는 규칙에는 demo 칸이 없다
        return w + _josa(w, m.group("p"))

    def id_noun_name(m):                            # 'U00017 상품은' → '<상품명>은'. 자기 ID 는 다음 규칙으로 넘긴다
        w = _name_of(m.group("id"), names, self_ids)
        return w + _josa(w, m.group("p")) if w else m.group(0)

    def id_noun(m):                                 # 'U00003 상품' → '이 상품'
        w = _name_of(m.group("id"), names, self_ids)
        return w + " " if w else "이 "

    def bare(m):
        w = _name_of(m.group("id"), names, self_ids) or "이 상품"
        return w + _josa(w, m.group("p"))

    text = R["bracket"].sub(bracket, text)
    text = R["noun_id"].sub(noun_id, text)
    if named:
        text = R["id_noun_name"].sub(id_noun_name, text)
    text = R["id_noun"].sub(id_noun, text)
    return R["bare"].sub(bare, text)


def _norm(s):
    return re.sub(r"[\s\W_]+", "", s or "")


def _strip_ids(text, rep, where, names=None, self_ids=()):
    if text and ID_RE.search(text):
        rep["ids_in_text"].append(where)
        return strip_ids_text(text, names=names, self_ids=self_ids).strip()
    return text


def _label(t):
    """고객 문장 속 ID 자리에 넣을 표시 이름. 상품명 뒤에 클래스 목록을 붙인다 ('<상품명> (A / C 클래스)').
    같은 펀드라도 클래스 · 계좌 구분이 다른 유닛은 상품명이 같아서 이름만으로는 구별되지 않는다.
    카드 제목 (render) 과 같은 꼴이지만, 카드는 클래스가 둘 이상일 때만 붙이고 여기서는 하나여도 붙인다.
    클래스는 검색 항목의 classes (묶인 유닛의 클래스까지 합친 것), 없으면 상품의 class_list. 둘 다 비면 상품명만."""
    p = t["product"]
    name = (p.get("fund_name") or "").strip()
    classes = t.get("classes") or p.get("class_list") or []
    if not name or not classes:
        return name                                 # 이름이 비면 그대로 비워 둔다 ('이 상품' 으로 바뀐다)
    return f"{name} ({' / '.join(classes)} 클래스)"


def verify(answer, top):
    """answer: generate 가 파싱한 JSON. top: 검색된 상품 목록. 반환: (정리한 답변, 검증 보고)."""
    by_id = {t["unit_id"]: t for t in top}
    for t in top:                                   # 묶인 클래스 유닛 ID 로 답해도 대표 항목으로 받는다
        for m in t.get("members", []):
            by_id.setdefault(m, t)
    names = {k: _label(t) for k, t in by_id.items()}   # 고객 문장 속 다른 상품 ID 를 표시 이름으로 바꿀 때 쓴다. 묶인 클래스 ID 도 그 묶음의 이름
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
        own = {t["unit_id"], *t.get("members", [])}  # 이 추천 자기 ID (클래스 유닛 포함). 모델이 클래스 ID 로 답해도 t 에서 잡는다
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
            reasons=[_strip_ids(x, rep, f"{t['unit_id']} reasons", names, own) for x in r.get("reasons", [])],
            excerpt=ex if ok else "", excerpt_given=ex,
            caution=_strip_ids(r.get("caution", ""), rep, f"{t['unit_id']} caution", names, own)))
    a["recommendations"] = recs
    nrec = []
    for r in a.get("not_recommended", []):
        pid = r.get("product_id", "").strip()
        if pid in by_id:
            nrec.append(dict(r, product_id=by_id[pid]["unit_id"], product_name=by_id[pid]["product"]["fund_name"]))
        else:
            rep["unknown_ids"].append(pid)
    a["not_recommended"] = nrec
    a["headline"] = _strip_ids(a.get("headline", ""), rep, "headline", names)          # 한 상품에 딸리지 않아 아는 ID 는 모두 표시 이름으로
    a["common_cautions"] = [_strip_ids(x, rep, "common_cautions", names) for x in a.get("common_cautions", [])]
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
