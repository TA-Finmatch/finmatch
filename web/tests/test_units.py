"""RAG 파이프라인 없이 도는 단위 시험: 상품 ID 마지막 검사, 대화 저장소, 가짜 Claude."""
import json
import os
import stat

import pytest

import conversations as cv
import fake_claude
import safety


# ── 상품 ID 마지막 검사 ──
@pytest.mark.parametrize("text, expected", [
    ("U00003는 맞아요", "이 상품는 맞아요"),          # 조사가 붙은 ID (rag/verify.py 의 \b 패턴이 놓치는 것)
    ("(U12345) 추천", "(이 상품) 추천"),
    ("상품 U99999.", "상품 이 상품."),
    ("XU00003 은 아님", "XU00003 은 아님"),            # 영문에 붙은 것은 ID 가 아님
    ("U000031 여섯 자리", "U000031 여섯 자리"),        # 숫자가 더 이어지면 아님
    ("VA-06931", "VA-06931"),                          # 질문 ID 는 건드리지 않음
])
def test_scrub_text(text, expected):
    assert safety.scrub_text(text) == expected


def test_scrub_nested():
    obj = {"a": ["U00001에", {"b": "x U00002"}], "U00003": 1, "n": 3, "t": None}
    out = safety.scrub(obj)
    assert not safety.has_id(json.dumps(out, ensure_ascii=False))
    assert out["n"] == 3 and out["t"] is None
    assert obj["a"][0] == "U00001에"                  # 원본은 그대로


# ── 대화 저장소 ──
@pytest.mark.parametrize("cid, ok", [
    (cv.new_id(), True),
    ("../../etc/passwd", False),
    ("a" * 31, False),
    ("A" * 32, False),                                  # 대문자는 서버가 만들지 않음
    ("0123456789abcdef0123456789abcdef", True),
    ("0123456789abcdef0123456789abcdef/../x", False),
    (None, False),
])
def test_valid_id(cid, ok):
    assert cv.valid_id(cid) is ok


def test_store_roundtrip_and_atomic(tmp_path):
    st = cv.Store(tmp_path / "conv")
    conv = st.new()
    conv["turns"].append(dict(user="질문", answer={"status": "routed", "message": "안내"}))
    conv["history"] = [{"role": "user", "text": "질문"}, {"role": "assistant", "text": "안내"}]
    st.save(conv)
    path = tmp_path / "conv" / f"{conv['id']}.json"
    assert path.exists()
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert [p.name for p in (tmp_path / "conv").iterdir()] == [path.name]     # 임시 파일이 남지 않음
    back = st.load(conv["id"])
    assert back["turns"] == conv["turns"] and back["history"] == conv["history"]


def test_store_rejects_bad_ids_and_broken_files(tmp_path):
    st = cv.Store(tmp_path)
    assert st.load("../../etc/passwd") is None
    with pytest.raises(ValueError):
        st._path("../x")
    cid = cv.new_id()
    (tmp_path / f"{cid}.json").write_text("{ 깨진 파일", encoding="utf-8")
    assert st.load(cid) is None
    other = cv.new_id()                                  # 파일 안의 id 가 이름과 다르면 받지 않음
    (tmp_path / f"{other}.json").write_text(json.dumps(dict(id=cid, turns=[])), encoding="utf-8")
    assert st.load(other) is None


def test_store_caps(tmp_path):
    st = cv.Store(tmp_path)
    conv = st.new()
    conv["turns"] = [dict(user="q", answer={})] * (cv.MAX_TURNS - 1)
    assert st.room_left(conv)
    conv["turns"].append(dict(user="q", answer={}))
    assert not st.room_left(conv)
    big = st.new()
    big["turns"] = [dict(user="가" * 1000, answer={})] * 5
    big["history"] = [{"role": "user", "text": "나" * (cv.MAX_BYTES // 3)}]
    assert not st.room_left(big)
    with pytest.raises(ValueError):
        big["history"].append({"role": "user", "text": "다" * cv.MAX_BYTES})
        st.save(big)


def test_store_one_turn_at_a_time(tmp_path):
    st = cv.Store(tmp_path)
    cid = cv.new_id()
    assert st.begin(cid, "첫 질문")
    assert not st.begin(cid, "둘째 질문")
    assert st.pending(cid) == "첫 질문"
    st.end(cid)
    assert st.pending(cid) is None and st.begin(cid, "다시")


# ── 가짜 Claude (rag/route.py · rag/generate.py 가 읽는 모양) ──
def _call(fc, system, content):
    r = fc.messages.create(model="m", max_tokens=1, system=system, messages=[{"role": "user", "content": content}])
    assert r.stop_reason == "end_turn" and r.usage.input_tokens > 0
    return json.loads("".join(b.text for b in r.content if b.type == "text"))


def test_fake_route(tmp_path):
    log = tmp_path / "fake.jsonl"
    fc = fake_claude.FakeClient(log_path=str(log), delay=0)
    sys_route = "당신은 금융 상품 추천 서비스의 입력 분류기입니다."
    assert _call(fc, sys_route, "<input>\n안녕하세요\n</input>")["category"] == "unrelated"
    d = _call(fc, sys_route, "<input>\n연금 펀드 추천\n</input>")
    assert d == dict(category="recommend", reply="", query="연금 펀드 추천")
    d = _call(fc, sys_route, "<history>\n고객: 첫 말\n서비스: 답\n</history>\n\n<input>\n둘째 말\n</input>")
    assert d["query"] == "첫 말 둘째 말"
    assert [json.loads(l)["kind"] for l in log.read_text(encoding="utf-8").splitlines()] == ["route"] * 3


def test_fake_generate():
    fc = fake_claude.FakeClient(delay=0)
    ctx = "\n\n".join(f'<product id="U0000{i}">\n상품명: 상품{i}\n투자전략: 이 투자신탁은 {i}번 전략으로 운용합니다. 둘째 문장.\n</product>'
                      for i in range(1, 4))
    d = _call(fc, "추천 도우미", f"<question>\n질문\n</question>\n\n<products>\n{ctx}\n</products>")
    assert [r["product_id"] for r in d["recommendations"]] == ["U00001", "U00002"]
    assert [r["product_id"] for r in d["not_recommended"]] == ["U00003"]
    assert d["recommendations"][0]["excerpt"] in "이 투자신탁은 1번 전략으로 운용합니다. 둘째 문장."
    assert d["recommendations"][0]["reasons"][0].startswith("U00001는")     # 화면에서는 지워져야 하는 ID
