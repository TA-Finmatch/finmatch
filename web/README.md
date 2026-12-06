# finmatch 데모 웹 (web/)

팀 RAG 파이프라인 (`rag/`) 을 브라우저에서 써 보는 데모 서버입니다. 맥 안에서만 열립니다 (127.0.0.1).
화면은 두 가지이고, 맨 위 메뉴의 탭으로 오갑니다.

| 화면 | 주소 | 하는 일 |
|---|---|---|
| 데모 모드 | `/` | 질문 하나를 넣으면 검색 결과 카드 10개를 먼저 보여 주고 (앞 3개가 답변 대상), 이어서 Claude 답변 (추천 이유 · 유의할 점) 을 채웁니다. 발표자 모드 (오른쪽 아래 스위치) 에서는 정답 순위 · 점수 · test 질문 목록이 보입니다. |
| 챗봇 모드 | `/chat` | 대화를 이어 가며 묻습니다 ("그중에 위험이 더 낮은 걸로" 처럼). 앞 대화는 `rag/pipeline.py` 의 `handle(질문, history)` 에 그대로 넘기고, 분류 단계가 대화 전체를 검색용 한 문장으로 다시 써서 검색합니다. |

`rag/` 코드는 고치지 않고 불러 씁니다. 상품 ID 는 화면으로 가지 않습니다 (모든 응답을 마지막에 한 번 더 검사해 `이 상품` 으로 바꿈).

## 준비

1. **모델 파일**: RAG 인계 자료의 `finmatch_rag_models.zip` 을 저장소 루트에서 풀어 `experiments/out/` 에 둡니다 (임베딩 모델 · LambdaMART · 임베딩, 약 2.2GB. git 에 없음).
2. **파이썬 패키지**: 저장소 루트 `.venv` (Python 3.12) 에 두 파일을 깝니다.
   ```
   uv venv .venv --python 3.12
   uv pip install --python .venv/bin/python -r requirements.txt -r web/requirements.txt
   ```
3. **API 키** (답변을 만들 때만): 저장소 루트 `.env` 에 `ANTHROPIC_API_KEY=...` 한 줄. 키가 없어도 서버는 뜨고, 검색과 미리 만들어 둔 예시 답변은 됩니다.

## 실행

```
web/run.sh
```

- 브라우저에서 `http://127.0.0.1:8501` (데모 모드) 또는 `http://127.0.0.1:8501/chat` (챗봇 모드). 처음 켤 때 파이프라인을 불러오느라 10~30초 걸립니다.
- 파이썬은 `PYTHON` 환경변수 → 저장소 루트 `.venv/bin/python` → `web/.venv/bin/python` 순으로 찾습니다.
- 키는 환경변수 `ANTHROPIC_API_KEY` → 저장소 루트 `.env` → Bitwarden (`bw` 가 있고 `BW_SESSION` 이 있을 때 `finmatch ANTHROPIC_API_KEY` 항목) 순으로 찾습니다. 비밀번호를 묻지 않고, 키를 화면이나 기록에 찍지 않습니다.
- 포트는 `PORT` (기본 8501). 같은 포트에 이미 데모 서버가 떠 있으면 끄고 새로 띄웁니다 (다시 띄울 때는 `web/run.sh` 를 한 번 더). 다른 프로그램이 쓰고 있으면 띄우지 않고 알려 줍니다.
- 끄기: 그 창에서 Ctrl+C.

서버가 만드는 파일 (모두 git 에 올리지 않음, `.gitignore`):

| 파일 | 내용 |
|---|---|
| `web/conversations/<대화 ID>.json` | 챗봇 대화 (질문 · 화면에 그린 답 · RAG 에 넘길 history). 대화 하나에 30턴 · 1MB 까지 |
| `web/rag_answers_cache.jsonl` | 예시 질문의 미리 만든 답 (Claude 원답) |
| `web/rag_requests.jsonl` | 요청별 분류 · 검증 · 비용 · 시간 (질문 · 답변 글은 적지 않음) |
| `web/server.log` | 서버 화면 기록 |

## 예시 질문 답 미리 만들기 (약 $0.2)

데모 모드의 예시 칩 4개와 챗봇 모드 첫 화면의 예시 단추 4개는 미리 만든 답을 씁니다. 키 없이도 바로 답이 나오고 돈이 들지 않습니다.

```
.venv/bin/python web/precompute_rag.py --dry-run    # API 를 부르지 않고 무엇을 만들지 확인
.venv/bin/python web/precompute_rag.py              # 없는 것만 만든다 (키 필요, 질문당 약 10초)
```

지시문 · 모델 · 검색 결과가 바뀌면 열쇠가 달라져 다시 만들어야 합니다 (`--dry-run` 이 알려 줌). 다른 곳의 저장본을 쓰려면 `FINMATCH_RAG_CACHE=/경로/rag_answers_cache.jsonl` 를 주고 띄웁니다.

## 시험

```
cd web
../.venv/bin/python -m pytest                  # 단위 시험 + 화면 시험 (가짜 Claude, 1분쯤)
```

- **가짜 Claude 시험 (기본)**: 실제 API 를 부르지 않습니다. 시험이 빈 포트에 서버를 직접 띄우고 (`FINMATCH_FAKE_CLAUDE=1`), 저장본 · 기록 · 대화 폴더는 임시 폴더를 씁니다. 화면은 시스템 Google Chrome (headless) 으로 봅니다. `.env` 에 키가 있어도 쓰지 않습니다.
  - 확인하는 것: 예시 칩 · 단추 → 카드 · 답, 빠진 카드 지우기, 위험 안내 줄이 늘 보이는지, 챗봇 단계 안내 (분류 → 검색 → 답변), 보낸 뒤 입력칸 비우기, 2턴에 1턴이 history 로 들어가는지, 새로 고침 뒤 복원, 새 대화, 인사 → 글 말풍선, 500자 한도 (화면 · 서버), 대화 ID 검사, 같은 대화 동시 턴 막기, 키 없는 서버에서 저장본 예시 · 안내 문구, 모든 API 응답과 화면에 상품 ID 가 없는지.
  - 모델 파일이 없으면 화면 시험은 건너뛰고 단위 시험만 돕니다. Chrome 이 없으면 화면 시험을 건너뜁니다.
- **실제 Claude 확인 (돈이 듦, 기본은 건너뜀)**: 이미 키를 넣고 띄운 서버에 대고 2턴 대화를 해 봅니다.
  ```
  FINMATCH_REAL=1 FINMATCH_BASE_URL=http://127.0.0.1:8501 ../.venv/bin/python -m pytest tests/test_real_smoke.py -s
  ```
  1턴 · 2턴이 모두 상품 답인지, 서버 대화 파일에 2턴이 남는지 보고, 서버 기록의 비용 · 시간을 찍습니다.

## 파일

| 파일 | 하는 일 |
|---|---|
| `server.py` | FastAPI 서버. 데모 모드 API (`/api/search`, `/api/answer`), 챗봇 API (`POST /api/chat` = NDJSON 스트림, `GET /api/chat/<ID>`), `/api/status` |
| `rag_bridge.py` | `rag/` 연결부. 파이프라인을 한 번 데우고, 단계 알림을 내는 하위 클래스로 `handle()` 을 그대로 부름. 저장본 · 화면용 JSON |
| `conversations.py` | 대화 파일 저장소 (ID 검사, 원자적 쓰기, 길이 한도, 같은 대화 동시 턴 막기) |
| `safety.py` | 화면으로 가는 모든 JSON 의 마지막 상품 ID 검사 |
| `fake_claude.py` | 시험용 가짜 Claude (`FINMATCH_FAKE_CLAUDE=1` 일 때만) |
| `precompute_rag.py` | 예시 답 미리 만들기 |
| `static/` | 화면. `common.js` (공통 카드 · 도우미), `demo.js` · `index.html` (데모 모드), `chat.js` · `chat.html` · `chat.css` (챗봇 모드), `app.css` (공통 디자인 값) |
| `tests/` | 단위 시험 · 화면 시험 · 실제 Claude 확인 |

## 알려진 한계

- 맥 한 대에서 쓰는 데모입니다. 로그인이 없고 127.0.0.1 에만 열립니다. 여러 사람이 같은 서버를 쓰는 용도가 아닙니다.
- 챗봇 대화는 서버 파일에만 있고 브라우저는 대화 ID 만 기억합니다. 지난 대화 목록은 없고, "새 대화" 를 누르면 앞 대화로 돌아갈 수 없습니다 (파일은 남음). 오래된 대화 파일을 지우는 기능은 없습니다.
- 답 하나에 보통 10초쯤 걸립니다 (분류 Haiku + 답변 Opus). 기다리는 동안 그 대화에서는 다음 질문을 보낼 수 없습니다.
- 오류 · 키 없음으로 끝난 턴은 대화에 남기지 않습니다 (다시 시도할 수 있게).
- 예시 답 저장본은 첫 턴에만 씁니다. 이어지는 질문은 언제나 실시간 (키 필요) 입니다.
- 가짜 Claude 시험은 화면 · 서버 흐름만 확인합니다. 실제 답의 품질 · 분류 정확도 · 비용은 실제 Claude 확인으로만 볼 수 있습니다.
- 글꼴 Pretendard (`static/fonts/`) 는 SIL Open Font License 1.1 입니다. 공개 저장소에 둘 때는 라이선스 파일을 함께 두는 것이 조건입니다.
