#!/bin/bash
# finmatch 데모 서버 (데모 모드 / · 챗봇 모드 /chat) 를 맥 안에서만 (127.0.0.1) 띄운다. 기록은 web/server.log 에 쌓인다.
# 어디서 돌려도 된다:  web/run.sh   (끄기: 이 창에서 Ctrl+C)
#
# 파이썬 (RAG 패키지가 깔린 것) 고르는 순서:
#   1) 환경변수 PYTHON  2) 저장소 루트 .venv/bin/python  3) web/.venv/bin/python
#   셋 다 없으면 안내만 찍고 끝난다 (종료 코드 1).
#
# 서버는 포트마다 하나만:
#   띄우기 전에 그 포트를 누가 듣고 있는지 본다. 데모 서버 ("uvicorn server:app --host 127.0.0.1 --port 같은 포트" 로 뜬 것.
#   옛 scratch/demo 서버도 이 모양이다) 면 끄고 포트가 빌 때까지 (최대 약 10초) 기다린 뒤 새로 띄운다.
#   다른 프로그램이면 그 PID · 명령을 알려 주고 띄우지 않는다 (종료 코드 1).
#   포트는 환경변수 PORT 로 바꾼다 (기본 8501. 시험용: PORT=8599 web/run.sh).
#
# 답변 (Claude) 에 쓰는 ANTHROPIC_API_KEY 찾는 순서 (키는 화면 · 기록에 찍지 않는다):
#   1) 이미 환경변수에 있으면 그대로  2) 저장소 루트 .env 에 ANTHROPIC_API_KEY=... 가 있으면 서버가 읽는다
#   3) bw 가 있고 BW_SESSION (잠금을 푼 세션) 이 있으면 Bitwarden 의 "finmatch ANTHROPIC_API_KEY" 항목. 비밀번호는 묻지 않는다
#   키가 있으면 예시 질문까지 모든 답을 실시간으로 만든다 (저장본을 쓰지 않음).
#   못 찾으면 경고 한 줄만 찍고 키 없이 띄운다 (검색은 된다. 미리 만든 예시 답 저장본이 있으면 예시 질문은 그것으로 답한다).
cd "$(dirname "$0")" || exit 1
WEB="$(pwd)"
REPO="$(cd .. && pwd)"
PORT="${PORT:-8501}"
LOG="$WEB/server.log"
say() { echo "$1" | tee -a "$LOG"; }

# ── 파이썬 ──
PY=""
for cand in "${PYTHON:-}" "$REPO/.venv/bin/python" "$WEB/.venv/bin/python"; do
  if [ -n "$cand" ] && [ -x "$cand" ]; then PY="$cand"; break; fi
done
if [ -z "$PY" ]; then
  say "[중단] 파이썬을 찾지 못했어요. 저장소 루트에 .venv 를 만들고 requirements.txt 와 web/requirements.txt 를 깔거나, PYTHON=/파이썬/경로 web/run.sh 로 알려 주세요."
  exit 1
fi
if ! "$PY" -c "import fastapi, uvicorn" 2>/dev/null; then
  say "[중단] ${PY} 에 fastapi · uvicorn 이 없어요. 그 파이썬으로 web/requirements.txt 를 깔아 주세요 (예: uv pip install --python ${PY} -r web/requirements.txt)."
  exit 1
fi

# ── API 키 ──
if [ "${FINMATCH_FAKE_CLAUDE:-}" = "1" ]; then
  say "[주의] FINMATCH_FAKE_CLAUDE=1: 실제 Claude 대신 시험용 가짜 답을 보여 줘요"
elif [ -n "${ANTHROPIC_API_KEY:-}" ]; then
  say "[키] 환경변수의 API 키를 써요"
elif [ -f "$REPO/.env" ] && grep -Eq '^[[:space:]]*ANTHROPIC_API_KEY[[:space:]]*=[[:space:]]*[^[:space:]]' "$REPO/.env"; then
  say "[키] 저장소 루트 .env 의 API 키를 써요"
elif command -v bw >/dev/null 2>&1 && [ -n "${BW_SESSION:-}" ]; then
  # 잠긴 금고에서 비밀번호를 묻느라 멈추지 않게 입력을 막고, bw 가 죽어도 (dyld 오류 등) 그 출력은 버린다
  KEY="$( { BW_NOINTERACTION=true bw get password "finmatch ANTHROPIC_API_KEY" </dev/null; } 2>/dev/null )" || KEY=""
  if [ -n "$KEY" ]; then
    export ANTHROPIC_API_KEY="$KEY"
    say "[키] Bitwarden 에서 API 키를 불러왔어요"
  else
    say "[경고] Bitwarden 에서 API 키를 불러오지 못했어요 (금고 잠김 · 항목 없음 · 오류). 답변 없이 검색만 돼요 (미리 만든 예시 답이 있으면 예시 질문은 그것으로 답해요)."
  fi
  unset KEY
else
  say "[경고] API 키가 없어요 (환경변수 · .env · Bitwarden 세션 모두 없음). 답변 없이 검색만 돼요 (미리 만든 예시 답이 있으면 예시 질문은 그것으로 답해요)."
fi

# ── 같은 포트에 이미 떠 있는 서버 확인 ──
listeners() { lsof -nP -t -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null; }
OURS=""
for pid in $(listeners); do
  cmd="$(ps -o command= -p "$pid" 2>/dev/null)"
  if printf '%s\n' "$cmd" | grep -Eq "uvicorn server:app --host 127\.0\.0\.1 --port ${PORT}( |\$)"; then
    OURS="$OURS $pid"
  else
    say "[중단] 포트 ${PORT} 을 다른 프로그램이 쓰고 있어요 (PID ${pid}: ${cmd:-알 수 없음}). 그 프로그램을 끄거나 PORT=다른번호 로 띄우세요."
    exit 1
  fi
done
if [ -n "$OURS" ]; then
  say "[알림] 포트 ${PORT} 에 떠 있던 데모 서버 (PID${OURS}) 를 끄고 새로 띄워요"
  kill $OURS 2>/dev/null
  for _ in $(seq 1 20); do
    [ -z "$(listeners)" ] && break
    sleep 0.5
  done
  if [ -n "$(listeners)" ]; then
    say "[중단] 10초를 기다려도 포트 ${PORT} 이 비지 않았어요 (PID $(listeners | tr '\n' ' ')). 직접 끈 뒤 다시 돌려 주세요."
    exit 1
  fi
fi

echo "브라우저에서 http://127.0.0.1:${PORT} (데모 모드) · http://127.0.0.1:${PORT}/chat (챗봇 모드) 을 여세요 (RAG 파이프라인을 불러오는 데 처음 한 번은 토큰 캐시를 만드느라 1분쯤, 그 뒤로는 10초쯤 걸려요)"
"$PY" -m uvicorn server:app --host 127.0.0.1 --port "$PORT" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
# 130 (Ctrl+C) · 143 (다른 run.sh 가 끔) 은 정상 종료로 본다
if [ "$rc" -ne 0 ] && [ "$rc" -ne 130 ] && [ "$rc" -ne 143 ]; then
  say "[오류] 서버가 종료 코드 ${rc} 로 끝났어요 (포트 ${PORT}). 위 기록을 확인하세요."
fi
exit "$rc"
