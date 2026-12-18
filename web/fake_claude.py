"""시험용 가짜 Claude (FINMATCH_FAKE_CLAUDE=1 일 때만 서버가 쓴다). 실제 API 를 부르지 않고, 돈이 들지 않는다.

rag/route.py 의 classify 와 rag/generate.py 의 generate 가 부르는 cl.messages.create(...) 를 흉내 낸다.
돌려주는 모양은 두 함수가 읽는 칸만 갖춘다: usage.input_tokens / output_tokens, stop_reason, content[].type / .text, model.
  * 분류 (system 이 route.SYSTEM): "안녕" 같은 인사면 unrelated, 그 밖은 recommend.
    query 는 이전 대화의 고객 말과 이번 입력을 이어 붙인 문장 (대화 기록이 실제로 쓰였는지 시험에서 볼 수 있게).
  * 답변 (그 밖): 받은 <products> 의 앞 2개를 추천한다. 발췌는 그 상품의 투자전략 글 앞부분을 그대로 옮겨 검증을 통과하고,
    이유 하나에는 상품 ID 뒤에 조사를 붙여 ("U00003는") 넣는다. 화면에는 이 ID 가 절대 가지 않아야 한다.
받은 요청은 FINMATCH_FAKE_LOG 파일 (JSONL) 에 한 줄씩 적는다 (시험이 둘째 턴에 첫 턴이 들어갔는지 확인한다).
한 번 부를 때마다 FINMATCH_FAKE_DELAY 초 (기본 0.8) 쉬어서, 화면의 단계 안내가 실제처럼 바뀌는지 볼 수 있다.
"""
import json
import os
import re
import threading
import time
from types import SimpleNamespace

GREETING = re.compile(r"^\s*(안녕|반가|하이|hello\b|hi\b)", re.IGNORECASE)
PRODUCT = re.compile(r'<product id="([^"]+)">(.*?)</product>', re.DOTALL)
TAG = lambda name: re.compile(rf"<{name}>\n?(.*?)\n?</{name}>", re.DOTALL)  # noqa: E731


def _tag(name, text):
    m = TAG(name).search(text)
    return m.group(1) if m else ""


class _Messages:
    def __init__(self, owner):
        self.owner = owner

    def create(self, **kw):
        return self.owner._create(**kw)


class FakeClient:
    def __init__(self, log_path=None, delay=None):
        self.log_path = log_path or os.environ.get("FINMATCH_FAKE_LOG")
        self.delay = float(os.environ.get("FINMATCH_FAKE_DELAY", "0.8")) if delay is None else delay
        self.messages = _Messages(self)
        self._lock = threading.Lock()

    def _record(self, kind, kw):
        if not self.log_path:
            return
        rec = dict(ts=time.time(), kind=kind, model=kw.get("model"), content=kw["messages"][0]["content"])
        with self._lock, open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _create(self, **kw):
        content = kw["messages"][0]["content"]
        kind = "route" if "입력 분류기" in (kw.get("system") or "") else "generate"
        self._record(kind, kw)
        if self.delay:
            time.sleep(self.delay)
        body = self._route(content) if kind == "route" else self._generate(content)
        text = json.dumps(body, ensure_ascii=False)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn", model=kw.get("model"),
            usage=SimpleNamespace(input_tokens=len(content), output_tokens=len(text)), _request_id="fake")

    @staticmethod
    def _route(content):
        text = _tag("input", content).strip()
        if GREETING.search(text):
            return dict(category="unrelated", query="",
                        reply="(시험용 가짜 답) 안녕하세요! 이 서비스는 여러 운용사의 펀드와 파생결합증권 중에서 "
                              "조건에 맞는 상품을 찾아 드려요. 투자 목적과 감당할 수 있는 위험 정도를 알려 주세요.")
        hist = _tag("history", content)
        users = [ln.split(":", 1)[1].strip() for ln in hist.splitlines() if ln.startswith("고객:")]
        return dict(category="recommend", reply="", query=" ".join(users + [text]) if hist else text)

    @staticmethod
    def _generate(content):
        products = PRODUCT.findall(_tag("products", content))
        recs, nrec = [], []
        for n, (pid, block) in enumerate(products):
            if n >= 2:
                nrec.append(dict(product_id=pid, reason="(시험용) 세 번째 상품은 뺐어요."))
                continue
            m = re.search(r"^투자전략: (.*)$", block, re.MULTILINE)
            strategy = (m.group(1) if m else "").replace(" …(이하 생략)", "").strip()
            excerpt = "" if strategy.startswith("(투자전략 글 없음)") else strategy[:40].strip()
            recs.append(dict(product_id=pid, excerpt=excerpt,
                             reasons=[f"{pid}는 시험용으로 적은 첫째 이유예요.", "시험용으로 적은 둘째 이유예요."],
                             caution="시험용 유의할 점이에요." if n == 0 else ""))
        return dict(customer_conditions=["(시험용)"], has_suitable=bool(recs),
                    headline=f"(시험용 가짜 답) 찾은 상품 중 {len(recs)}개를 골랐어요.",
                    recommendations=recs, not_recommended=nrec, common_cautions=["시험용 공통 주의점이에요."])
