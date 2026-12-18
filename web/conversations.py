"""챗봇 모드의 대화 저장소. 대화 하나 = 파일 하나 (web/conversations/<대화 ID>.json, git 에 올리지 않음).

브라우저는 대화 ID 만 들고 있고, 대화 내용 (화면에 그린 답 · RAG 에 넘길 history) 은 서버가 이 파일에 둔다.
  * 대화 ID 는 서버가 만든다 (secrets.token_hex(16) = 소문자 16진수 32자). 그 모양이 아니면 파일 경로를 만들지 않는다 (경로 꺾기 방지).
  * 쓰기는 같은 폴더의 임시 파일에 쓴 뒤 os.replace 로 바꿔 끼운다 (쓰다 끊겨도 반쪽 파일이 남지 않음).
  * 대화 하나에 턴은 MAX_TURNS 개, 파일은 MAX_BYTES 까지. 넘으면 새 대화를 시작하라고 안내한다.
  * 같은 대화에 턴이 동시에 두 개 돌지 않게 begin / end 로 막는다 (서버 메모리, 서버를 다시 켜면 풀림).
RAG 파이프라인을 불러오지 않으므로 단위 시험에서 바로 쓸 수 있다.
"""
import json
import os
import re
import secrets
import tempfile
import threading
import time
from pathlib import Path

FORMAT = 1
MAX_TURNS = 30                 # 대화 하나에 고객 질문 수
MAX_BYTES = 1_000_000          # 대화 파일 하나의 크기
ID_RE = re.compile(r"[0-9a-f]{32}")

MSG_TOO_LONG = "이 대화가 너무 길어졌어요. '새 대화' 를 눌러 다시 시작해 주세요."
MSG_BUSY = "앞 질문의 답을 아직 만들고 있어요. 잠시만 기다려 주세요."


def valid_id(cid):
    return isinstance(cid, str) and ID_RE.fullmatch(cid) is not None


def new_id():
    return secrets.token_hex(16)


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


class Store:
    def __init__(self, folder):
        self.dir = Path(folder)
        self._busy = {}                # 대화 ID → 지금 답을 만들고 있는 질문 글
        self._lock = threading.Lock()

    def _path(self, cid):
        if not valid_id(cid):
            raise ValueError("잘못된 대화 ID")
        return self.dir / f"{cid}.json"

    def new(self):
        return dict(format=FORMAT, id=new_id(), created=now(), updated=now(), turns=[], history=[])

    def load(self, cid):
        """없거나, ID 모양이 틀리거나, 파일이 깨졌으면 None."""
        if not valid_id(cid):
            return None
        try:
            with open(self._path(cid), "rb") as f:
                raw = f.read(MAX_BYTES + 1)
            d = json.loads(raw.decode("utf-8"))
        except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
            return None
        if not isinstance(d, dict) or d.get("id") != cid or not isinstance(d.get("turns"), list):
            return None
        d.setdefault("history", [])
        return d

    def room_left(self, conv):
        """턴을 하나 더 넣을 수 있으면 True."""
        if len(conv["turns"]) >= MAX_TURNS:
            return False
        return len(json.dumps(conv, ensure_ascii=False).encode("utf-8")) < MAX_BYTES * 0.9

    def save(self, conv):
        path = self._path(conv["id"])
        conv["updated"] = now()
        data = json.dumps(conv, ensure_ascii=False, indent=1).encode("utf-8")
        if len(data) > MAX_BYTES:
            raise ValueError("대화 파일이 너무 커요")
        self.dir.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{conv['id']}.", suffix=".tmp", dir=self.dir)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp, 0o600)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
            raise

    # ── 같은 대화에 턴 하나씩 ──
    def begin(self, cid, text):
        with self._lock:
            if cid in self._busy:
                return False
            self._busy[cid] = text
            return True

    def end(self, cid):
        with self._lock:
            self._busy.pop(cid, None)

    def pending(self, cid):
        with self._lock:
            return self._busy.get(cid)
