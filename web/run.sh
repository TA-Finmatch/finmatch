#!/bin/bash
# finmatch 데모 서버를 맥 안에서만 (127.0.0.1:8501) 띄운다. 기록은 server.log 에 쌓인다.
# 끄기: 이 창에서 Ctrl+C (nohup 으로 띄웠으면 pkill -f "uvicorn server:app --host 127.0.0.1 --port 8501")
#
# 서버는 한 번에 하나만 (2026-12-06):
#   띄우기 전에 그 포트를 누가 듣고 있는지 본다. 이 데모 서버 (uvicorn server:app ... --port 같은 포트) 면 끄고 포트가 빌 때까지
#   (최대 약 10초) 기다린 뒤 새로 띄운다. 그래서 다시 띄울 때는 그냥 ./run.sh 를 한 번 더 돌리면 된다.
#   다른 프로그램이면 그 PID · 명령을 알려 주고 띄우지 않는다 (종료 코드 1).
#   포트는 환경변수 PORT 로 바꿀 수 있다 (기본 8501. 시험용: PORT=8599 ./run.sh).
#   uvicorn 이 실패하면 (포트 충돌 등) 종료 코드를 server.log 에 남기고 그 코드로 끝난다.
#
# 답변 (Claude) 에 쓰는 ANTHROPIC_API_KEY:
#   이미 환경변수에 있으면 그대로 쓴다. 없으면 Bitwarden 의 "finmatch ANTHROPIC_API_KEY" 항목을 읽는다
#   (잠금을 푼 세션 BW_SESSION 이 있어야 함). 못 읽으면 경고 한 줄만 찍고 키 없이 띄운다 (검색 · 저장된 예시 답변은 된다).
#   키는 이 스크립트 안의 변수와 서버 환경변수에만 있고, 파일이나 기록에 쓰지 않는다.
cd "$(dirname "$0")"
PORT="${PORT:-8501}"

if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
  # bw 가 잠긴 금고에서 비밀번호를 묻느라 멈추지 않게 입력을 막고, bw 가 죽어도 (dyld 오류 등) 그 출력은 버린다
  KEY="$( { BW_NOINTERACTION=true bw get password "finmatch ANTHROPIC_API_KEY" </dev/null; } 2>/dev/null )" || KEY=""
  if [ -n "$KEY" ]; then
    export ANTHROPIC_API_KEY="$KEY"
    echo "[키] Bitwarden 에서 API 키를 불러왔어요" | tee -a server.log
  else
    echo "[경고] Bitwarden 에서 API 키를 불러오지 못했어요 (bw 없음 · 금고 잠김 · 오류). 답변 없이 검색만 돼요." | tee -a server.log
  fi
  unset KEY
fi

# ── 같은 포트에 이미 떠 있는 서버 확인 ──
listeners() { lsof -nP -t -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null; }
OURS=""
for pid in $(listeners); do
  cmd="$(ps -o command= -p "$pid" 2>/dev/null)"
  if printf '%s\n' "$cmd" | grep -Eq "uvicorn server:app --host 127\.0\.0\.1 --port ${PORT}( |\$)"; then
    OURS="$OURS $pid"
  else
    echo "[중단] 포트 ${PORT} 을 다른 프로그램이 쓰고 있어요 (PID ${pid}: ${cmd:-알 수 없음}). 그 프로그램을 끄거나 PORT=다른번호 로 띄우세요." | tee -a server.log
    exit 1
  fi
done
if [ -n "$OURS" ]; then
  echo "[알림] 포트 ${PORT} 에 떠 있던 데모 서버 (PID${OURS}) 를 끄고 새로 띄워요" | tee -a server.log
  kill $OURS 2>/dev/null
  for _ in $(seq 1 20); do
    [ -z "$(listeners)" ] && break
    sleep 0.5
  done
  if [ -n "$(listeners)" ]; then
    echo "[중단] 10초를 기다려도 포트 ${PORT} 이 비지 않았어요 (PID $(listeners | tr '\n' ' ')). 직접 끈 뒤 다시 돌려 주세요." | tee -a server.log
    exit 1
  fi
fi

echo "브라우저에서 http://127.0.0.1:${PORT} 을 여세요 (RAG 파이프라인을 불러오는 데 10초쯤 걸려요)"
.venv/bin/uvicorn server:app --host 127.0.0.1 --port "$PORT" 2>&1 | tee -a server.log
rc=${PIPESTATUS[0]}
# 130 (Ctrl+C) · 143 (다른 run.sh 가 끔) 은 정상 종료로 본다
if [ "$rc" -ne 0 ] && [ "$rc" -ne 130 ] && [ "$rc" -ne 143 ]; then
  echo "[오류] 서버가 종료 코드 ${rc} 로 끝났어요 (포트 ${PORT}). 위 기록을 확인하세요." | tee -a server.log
fi
exit "$rc"
