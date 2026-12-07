"""시험 준비물. 실제 Claude API 는 절대 부르지 않는다.

  * fake_server : 가짜 Claude (FINMATCH_FAKE_CLAUDE=1) 서버. 저장본 · 기록 · 대화 폴더는 모두 임시 폴더 (진짜 저장본을 읽거나 고치지 않음).
  * fake_cached_server: 가짜 Claude 서버인데 예시 4개의 저장본이 채워져 있다. 키가 있으면 저장본을 보지 않고
                  예시도 실시간으로 답하는지 본다 (2026-12-07 진우님 결정: 저장본은 키가 없을 때만).
  * nokey_server: 키 없는 서버 (FINMATCH_NO_KEY=1 이라 .env 가 있어도 키를 쓰지 않음). 저장본은 가짜 Claude 로 미리 채운 임시 파일.
  저장본의 결론 (headline) 앞에는 CACHE_MARK 를 붙여 둔다. 화면에 이 글이 보이면 저장본에서 나온 답이다.
  * nokey_empty_server: 키도 저장본도 없는 서버 (저장본을 받지 않은 팀원의 맥과 같음). 예시 질문도 답하지 못한다.
  * page        : 시스템 Google Chrome (headless). 시험이 끝나면 이 페이지가 받은 /api/ 응답 전부에 상품 ID 가 없는지 확인한다.
서버를 띄우려면 모델 파일 (experiments/out) 이 있어야 한다. 없으면 화면 시험은 건너뛴다 (단위 시험은 돈다).
"""
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[1]
REPO = WEB.parent
sys.path.insert(0, str(WEB))

ID_STRICT = re.compile(r"(?<![A-Za-z0-9])U\d{5}(?!\d)")
CACHE_MARK = "(시험용 저장본 답)"   # 저장본에만 있는 글. 실시간 가짜 답에는 없다
STARTUP_TIMEOUT = 300           # 처음 한 번은 토큰 캐시를 만드느라 1분쯤, 그 뒤로는 10초쯤 걸린다


def have_models():
    return (REPO / "experiments" / "out" / "models").exists()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def base_env(tmp, **extra):
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "FINMATCH_FAKE_CLAUDE", "FINMATCH_NO_KEY")}
    env.update(FINMATCH_RAG_CACHE=str(tmp / "cache.jsonl"), FINMATCH_RAG_LOG=str(tmp / "requests.jsonl"),
               FINMATCH_CONV_DIR=str(tmp / "conversations"), FINMATCH_FAKE_LOG=str(tmp / "fake_requests.jsonl"),
               PYTHONUNBUFFERED="1")
    env.update(extra)
    return env


class Server:
    def __init__(self, tmp, env):
        self.tmp, self.env, self.port = tmp, env, free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.log = tmp / "server.out"
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "server:app", "--host", "127.0.0.1", "--port", str(self.port)],
            cwd=WEB, env=env, stdout=open(self.log, "wb"), stderr=subprocess.STDOUT)
        t0 = time.time()
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError("시험 서버가 꺼졌어요:\n" + self.log.read_text(errors="replace")[-3000:])
            try:
                self.status = self.get_json("/api/status")
                break
            except OSError:
                if time.time() - t0 > STARTUP_TIMEOUT:
                    self.stop()
                    raise RuntimeError("시험 서버가 제때 뜨지 않았어요")
                time.sleep(0.5)

    def get_json(self, path):
        with urllib.request.urlopen(self.url + path, timeout=10) as r:
            return json.loads(r.read())

    def post(self, path, obj):
        """반환: (상태 코드, 본문 바이트)."""
        req = urllib.request.Request(self.url + path, data=json.dumps(obj).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def fake_requests(self):
        p = self.tmp / "fake_requests.jsonl"
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []

    def requests_log(self):
        """서버의 요청 기록 (rag_requests.jsonl 자리의 임시 파일)."""
        p = self.tmp / "requests.jsonl"
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []

    def conversations(self):
        d = self.tmp / "conversations"
        return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in d.glob("*.json")} if d.exists() else {}

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(15)
            except subprocess.TimeoutExpired:
                self.proc.kill()


needs_models = pytest.mark.skipif(not have_models(), reason="모델 파일 (experiments/out) 이 없어 서버 시험을 건너뜀")


@pytest.fixture(scope="session")
def fake_server(tmp_path_factory):
    if not have_models():
        pytest.skip("모델 파일 (experiments/out) 이 없어요")
    tmp = tmp_path_factory.mktemp("fake")
    s = Server(tmp, base_env(tmp, FINMATCH_FAKE_CLAUDE="1", FINMATCH_FAKE_DELAY="0.8"))
    assert s.status == {"has_key": True, "fake": True}
    yield s
    s.stop()


def fill_cache(tmp):
    """예시 4개의 저장본을 가짜 Claude 로 임시 파일에 만들고, 결론 앞에 CACHE_MARK 를 붙인다 (열쇠는 요청의 해시라 그대로 맞음).
    만들 때 생긴 가짜 Claude 기록은 지운다 (서버가 부른 것만 남게)."""
    pre = subprocess.run([sys.executable, "precompute_rag.py"], cwd=WEB, capture_output=True, text=True, timeout=STARTUP_TIMEOUT,
                         env=base_env(tmp, FINMATCH_FAKE_CLAUDE="1", FINMATCH_FAKE_DELAY="0"))
    assert pre.returncode == 0, pre.stdout[-2000:] + pre.stderr[-2000:]
    path = tmp / "cache.jsonl"
    recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(recs) == 4
    for rec in recs:
        a = rec["generation"]["answer"]
        a["headline"] = f"{CACHE_MARK} {a['headline']}"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    (tmp / "fake_requests.jsonl").unlink(missing_ok=True)


@pytest.fixture(scope="session")
def fake_cached_server(tmp_path_factory):
    """저장본이 채워진 가짜 Claude 서버. 키가 있으니 예시도 실시간이어야 한다 (저장본을 쓰면 CACHE_MARK 가 보임)."""
    if not have_models():
        pytest.skip("모델 파일 (experiments/out) 이 없어요")
    tmp = tmp_path_factory.mktemp("fake_cached")
    fill_cache(tmp)
    s = Server(tmp, base_env(tmp, FINMATCH_FAKE_CLAUDE="1", FINMATCH_FAKE_DELAY="0.3"))
    assert s.status == {"has_key": True, "fake": True}
    yield s
    s.stop()


@pytest.fixture(scope="session")
def nokey_server(tmp_path_factory):
    """예시 4개의 저장본을 가짜 Claude 로 임시 파일에 만든 뒤, 키 없는 서버가 그 저장본을 읽는다."""
    if not have_models():
        pytest.skip("모델 파일 (experiments/out) 이 없어요")
    tmp = tmp_path_factory.mktemp("nokey")
    fill_cache(tmp)
    s = Server(tmp, base_env(tmp, FINMATCH_NO_KEY="1"))
    assert s.status == {"has_key": False, "fake": False}
    yield s
    s.stop()


@pytest.fixture(scope="session")
def nokey_empty_server(tmp_path_factory):
    """키도 저장본도 없는 서버. 저장본 파일은 임시 폴더의 없는 경로라 진짜 저장본을 읽지 않는다."""
    if not have_models():
        pytest.skip("모델 파일 (experiments/out) 이 없어요")
    tmp = tmp_path_factory.mktemp("nokey_empty")
    s = Server(tmp, base_env(tmp, FINMATCH_NO_KEY="1"))
    assert s.status == {"has_key": False, "fake": False}
    assert not (tmp / "cache.jsonl").exists()
    yield s
    s.stop()


@pytest.fixture(scope="session")
def browser():
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch(channel="chrome", headless=True)
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"시스템 Google Chrome 을 열지 못했어요: {e}")
        yield b
        b.close()


# 진행 말풍선이 지나온 단계를 모아 둔다 (말풍선이 답으로 바뀐 뒤에도 남게)
STAGE_RECORDER = """
window.__trails = [];
new MutationObserver((records) => {
  for (const r of records) {
    const el = r.target;
    if (r.type === "attributes" && el.classList && el.classList.contains("progress") && el.dataset.trail) {
      window.__trails.push(el.dataset.trail);
    }
  }
}).observe(document, { subtree: true, attributes: true, attributeFilter: ["data-trail"] });
"""


@pytest.fixture
def page(browser):
    ctx = browser.new_context(locale="ko-KR", viewport={"width": 1200, "height": 900})
    ctx.add_init_script(STAGE_RECORDER)
    pg = ctx.new_page()
    pg.set_default_timeout(20_000)
    responses = []
    pg.on("response", lambda r: responses.append(r) if "/api/" in r.url else None)
    yield pg
    # 이 페이지가 받은 모든 API 응답 본문에 상품 ID 가 없어야 한다
    leaks = []
    for r in responses:
        try:
            body = r.body().decode("utf-8", "replace")
        except Exception:  # noqa: BLE001  (끊긴 요청 등)
            continue
        if ID_STRICT.search(body):
            leaks.append(r.url)
    ctx.close()
    assert not leaks, f"상품 ID 가 화면 응답에 섞임: {leaks}"
