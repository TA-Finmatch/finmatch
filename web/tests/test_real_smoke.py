"""실제 Claude 를 쓰는 짧은 확인 (돈이 든다. 실제 비용은 끝에 서버 기록에서 찍는다). 기본으로는 건너뛴다.

이미 떠 있는 서버 (키가 있는 서버) 에 대고 돈다. 이 시험이 서버를 띄우지 않는다.
  FINMATCH_REAL=1 FINMATCH_BASE_URL=http://127.0.0.1:8501 python -m pytest tests/test_real_smoke.py -s
서버가 대화 · 기록을 다른 곳에 두면 FINMATCH_CONV_DIR · FINMATCH_RAG_LOG 를 서버와 같게 준다 (기본: web/conversations, web/rag_requests.jsonl).
확인하는 것: 1턴 추천 → 2턴 이어 묻기 (앞 대화를 기억해 다시 고름) 가 둘 다 상품 답을 주는지, 서버 대화 파일에 2턴이 남는지.
질문 · 답변 글은 찍지 않고, 서버 기록의 비용 · 시간만 찍는다.
"""
import json
import os
import time
import urllib.request
from pathlib import Path

import pytest

from conftest import ID_STRICT

WEB = Path(__file__).resolve().parents[1]
BASE = os.environ.get("FINMATCH_BASE_URL", "http://127.0.0.1:8501").rstrip("/")
CONV_DIR = Path(os.environ.get("FINMATCH_CONV_DIR", WEB / "conversations"))
LOG = Path(os.environ.get("FINMATCH_RAG_LOG", WEB / "rag_requests.jsonl"))
Q1 = "30대 직장인인데 세액공제 되는 연금 펀드 추천해줘"
Q2 = "그중에 위험등급이 더 낮은 걸로만 다시 골라줘"

pytestmark = pytest.mark.skipif(os.environ.get("FINMATCH_REAL") != "1", reason="FINMATCH_REAL=1 일 때만 (실제 API 비용이 듦)")


def status():
    try:
        with urllib.request.urlopen(BASE + "/api/status", timeout=10) as r:
            return json.loads(r.read())
    except OSError as e:
        pytest.skip(f"{BASE} 에 서버가 없어요 ({e})")


def chat(cid, text):
    """반환: (대화 ID, 단계 목록, 화면용 답, 걸린 초)."""
    req = urllib.request.Request(BASE + "/api/chat", method="POST", headers={"Content-Type": "application/json"},
                                 data=json.dumps({"conversation_id": cid, "message": text}).encode())
    t0, stages, answer = time.time(), [], None
    with urllib.request.urlopen(req, timeout=180) as r:
        for line in r:
            assert not ID_STRICT.search(line.decode("utf-8")), "상품 ID 가 응답에 섞임"
            ev = json.loads(line)
            if ev["type"] == "start":
                cid = ev["conversation_id"]
            elif ev["type"] == "stage":
                stages.append(ev["stage"])
            elif ev["type"] == "done":
                answer = ev["turn"]["answer"]
            elif ev["type"] == "error":
                pytest.fail("서버 오류: " + ev.get("message", ""))
    return cid, stages, answer, time.time() - t0


def test_real_two_turns():
    st = status()
    if not st.get("has_key") or st.get("fake"):
        pytest.skip("서버에 실제 API 키가 없어요 (또는 가짜 Claude 모드)")
    cid, s1, a1, t1 = chat(None, Q1)
    assert a1["status"] == "ok" and a1["items"], f"1턴이 상품 답이 아님: {a1['status']}"
    assert s1 == ["route", "retrieve", "generate"]
    cid2, s2, a2, t2 = chat(cid, Q2)
    assert cid2 == cid
    assert a2["status"] == "ok" and a2["items"], f"2턴이 상품 답이 아님: {a2['status']}"
    print(f"\n1턴 {t1:.1f}초 · 추천 {len(a1['items'])}개 / 2턴 {t2:.1f}초 · 추천 {len(a2['items'])}개")

    path = CONV_DIR / f"{cid}.json"
    if path.exists():
        conv = json.loads(path.read_text(encoding="utf-8"))
        assert len(conv["turns"]) == 2 and len(conv["history"]) == 4
        print(f"대화 파일: 턴 {len(conv['turns'])}개 · history {len(conv['history'])}줄")
    else:
        pytest.fail(f"대화 파일이 없어요: {path} (서버와 다른 폴더면 FINMATCH_CONV_DIR 를 맞춰 주세요)")

    if LOG.exists():
        recs = [json.loads(l) for l in LOG.read_text(encoding="utf-8").splitlines() if l.strip()]
        mine = [r for r in recs if r.get("event") == "chat" and r.get("conversation") == cid[:6]]
        for r in mine:
            ro = r.get("route") or {}
            print(f"  턴 {r['turn']}: 상태 {r['status']} · 분류 {ro.get('category')} · 비용 ${r.get('cost_usd') or 0:.4f} · "
                  f"시간 {r.get('timing')}")
        print(f"  합계 ${sum(r.get('cost_usd') or 0 for r in mine):.4f}")
