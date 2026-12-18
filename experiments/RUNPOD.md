> 2026-12 정리: 효과가 없던 시도의 스크립트는 `experiments/archive/` 로 옮겼다 (step9, step21 등). 아래 명령은 그 경로에 맞춰 고쳤다. step28c, step29 는 저장소에서 뺐고 git 이력에만 있다.


---

# 재순위화(cross-encoder) 파인튜닝: step9

현재 최고 파이프라인(step5 확장 + bge-m3-ft) 후보 상위 30개를 `BAAI/bge-reranker-v2-m3`로 다시 매깁니다.
후보 만들기(prep)는 이미 끝나 있어서 `rerank_train_cands.jsonl`만 올리면 됩니다.

## A. 파드 만들기
- 24GB GPU (RTX 4090 / A5000 / L4), Template: **PyTorch**, Container Disk 30GB, Volume 50GB.
- 접속 정보(IP, PORT)는 Connect 화면의 "SSH over exposed TCP"에서 확인. 아래 `<IP>`, `<PORT>`를 바꿔 쓰세요.

## B. 파일 올리기 (맥북 터미널에서, 폴더를 정확한 위치에 둡니다)
`scp -r 폴더`는 위치가 틀어지기 쉬워서 파일 하나씩 목적지를 정해 올립니다.
```
cd /Users/hyewon/Documents/ChatGPT/finmatch
export IP=<IP> PORT=<PORT>
ssh -p $PORT root@$IP "mkdir -p /workspace/finmatch/{evaluation,experiments/archive,experiments/splits,experiments/out,data/processed/v3}"

scp -P $PORT evaluation/evaluation.py root@$IP:/workspace/finmatch/evaluation/
scp -P $PORT experiments/requirements_pod.txt root@$IP:/workspace/finmatch/experiments/
scp -P $PORT experiments/archive/step9_rerank.py root@$IP:/workspace/finmatch/experiments/archive/
scp -P $PORT experiments/splits/train_ids.txt experiments/splits/dev_ids.txt root@$IP:/workspace/finmatch/experiments/splits/
scp -P $PORT experiments/out/rerank_train_cands.jsonl experiments/out/candidates_step6_dev.jsonl experiments/out/candidates_step6_test.jsonl root@$IP:/workspace/finmatch/experiments/out/
scp -P $PORT data/processed/v3/corpus.jsonl data/processed/v3/validation.jsonl data/processed/v3/test.jsonl root@$IP:/workspace/finmatch/data/processed/v3/

ssh -p $PORT root@$IP "find /workspace/finmatch -type f | sort"      # 위 10~12개 파일이 보여야 함
```

## C. 실행 (파드 터미널)
```
cd /workspace/finmatch
pip install -r experiments/requirements_pod.txt
nohup python -u experiments/archive/step9_rerank.py train --name rr-v2m3 > rr.log 2>&1 &
tail -f rr.log          # Ctrl-C 로 빠져나와도 학습은 계속됩니다
```
- 처음에 `[학습 전] dev ...` 줄과 "상한" 문장이 나옵니다. 그 뒤 `step N/...` 줄이 20 step마다 나옵니다.
- 메모리 부족(OOM)이면: `--micro 1`, 그래도 안 되면 `--max-len 384`.
- 시간은 측정 전 추정입니다: 에폭당 40~60분 + 채점 합 약 15분, 전체 약 2시간. 처음 `step 1` 이후 속도를 보고 판단하세요.
- 끝나면 로그 마지막에 `저장: rerank_rr-v2m3_dev/test.jsonl` 이 나옵니다.

## D. 가져오기 (맥북, 이 3개만)
```
cd /Users/hyewon/Documents/ChatGPT/finmatch
scp -P $PORT root@$IP:/workspace/finmatch/experiments/out/rerank_rr-v2m3_dev.jsonl experiments/out/
scp -P $PORT root@$IP:/workspace/finmatch/experiments/out/rerank_rr-v2m3_test.jsonl experiments/out/
scp -P $PORT root@$IP:/workspace/finmatch/experiments/out/rerank_rr-v2m3_report.json experiments/out/
```
받은 직후 RunPod 콘솔에서 파드를 **Stop 후 Terminate** 하세요. (모델 가중치는 필요 없습니다.)

## E. 평가 (맥북, GPU 불필요)
```
python3 experiments/archive/step9_rerank.py eval --name rr-v2m3
```
dev 1,000개에서 1차 점수와 재순위화 점수를 섞는 비율 w를 고르고, test를 그 w로 채점합니다(1차/재순위화만/선택 w 비교, seen/unseen 포함).

---

# bi-encoder 파인튜닝 강화: step10 (변형 A/B/C + 최종 모델)

변형 (모두 dev 1,000개로만 비교):
- **A**: bge-m3, 어려운 부정 예시 2개(1차 파인튜닝 모델의 상위 후보 + TF-IDF 후보를 번갈아), 3 에폭
- **B**: A + 코퍼스 자기지도 쌍(상품명→글, 속성 나열→글). 처음 보는 상품 대비
- **C**: A와 같은 방식, KURE-v1에서 시작
- **최종**: A/B/C 중 dev 임베딩 단독 점수가 가장 높은 방식으로 validation 6,400개 전부를 학습(`--final-auto`). test는 쓰지 않습니다.

## A. 파드: 24GB GPU, PyTorch 템플릿, Container Disk 40GB, Volume 60GB. 접속 정보 `<IP>`, `<PORT>`.

## B. 올리기 (맥북, 파일마다 목적지 지정)
```
cd /Users/hyewon/Documents/ChatGPT/finmatch
export IP=<IP> PORT=<PORT>
ssh -p $PORT root@$IP "mkdir -p /workspace/finmatch/{evaluation,experiments/archive,experiments/splits,experiments/out/embeddings/bge-m3-ft,data/processed/v3}"

scp -P $PORT evaluation/evaluation.py root@$IP:/workspace/finmatch/evaluation/
scp -P $PORT experiments/step8_finetune.py experiments/step10_variants.py experiments/requirements_pod.txt root@$IP:/workspace/finmatch/experiments/
scp -P $PORT experiments/splits/train_ids.txt experiments/splits/dev_ids.txt root@$IP:/workspace/finmatch/experiments/splits/
scp -P $PORT experiments/out/candidates_baseline_validation.jsonl root@$IP:/workspace/finmatch/experiments/out/
scp -P $PORT experiments/out/embeddings/bge-m3-ft/corpus.npy experiments/out/embeddings/bge-m3-ft/validation.npy root@$IP:/workspace/finmatch/experiments/out/embeddings/bge-m3-ft/
scp -P $PORT data/processed/v3/corpus.jsonl data/processed/v3/validation.jsonl data/processed/v3/test.jsonl root@$IP:/workspace/finmatch/data/processed/v3/

ssh -p $PORT root@$IP "find /workspace/finmatch -type f | sort"     # 파일 12개가 보여야 함
```

## C. 실행 (파드 터미널)
```
cd /workspace/finmatch
pip install -r experiments/requirements_pod.txt
nohup python -u experiments/step10_variants.py --variants A,B,C > v.log 2>&1 &
tail -f v.log
```
- 변형 하나가 끝날 때마다 `저장: .../embeddings/ft-A/` 줄이 나옵니다. 에폭마다 `dev 임베딩 단독` 점수가 찍힙니다.
- 시간은 측정 전 추정입니다. 지난번(부정 예시 1개, 2 에폭)이 약 16분이었고, 이번은 부정 예시 2개 3 에폭이라 변형 하나당 약 30~40분, B는 쌍이 많아 더 걸립니다. 세 개 합쳐 약 2시간 안팎.
- 시간이 부족하면 `--variants A,C` 처럼 골라서 돌리세요. 한 변형이 실패해도 다음으로 넘어갑니다.
- OOM이면 `--mini-batch 8`을 step8 인자에 추가해야 하므로 `step10_variants.py` 안 `extra` 대신, 해당 변형을 `python -u experiments/step8_finetune.py ... --mini-batch 8` 로 직접 돌릴 수도 있습니다(지난번 설정은 문제없었음).
- 변형이 끝나면 같은 파드에서 최종 모델 (약 40분 추정):
```
nohup python -u experiments/step10_variants.py --final-auto > final.log 2>&1 &
tail -f final.log
```
처음에 `변형 A: dev 임베딩 단독 NDCG@3 ...` 줄로 선택 결과가 나오고, 그 방식으로 `ft-final-<변형>`을 만듭니다.

## D. 받기 (맥북)
```
cd /Users/hyewon/Documents/ChatGPT/finmatch
mkdir -p experiments/out/embeddings
for n in ft-A ft-B ft-C; do scp -P $PORT -r root@$IP:/workspace/finmatch/experiments/out/embeddings/$n experiments/out/embeddings/ ; done   # 없는 변형은 오류가 나도 괜찮음
scp -P $PORT root@$IP:/workspace/finmatch/experiments/out/finetune_ft-*_report.json experiments/out/
scp -P $PORT -r root@$IP:/workspace/finmatch/experiments/out/embeddings/ft-final-* experiments/out/embeddings/
```
받은 직후 파드를 **Stop 후 Terminate**.

## E. 평가 (맥북)
```
python3 experiments/step6_embed_combine.py dev ft-A ft-B ft-C        # 변형별 임베딩 단독 + step5 결합, δ 는 dev 로 선택
python3 experiments/step6_embed_combine.py final                     # 선택된 변형(학습 train만)으로 test 1회
python3 experiments/step6_embed_combine.py final <선택된이름>=ft-final-<변형>   # 최종 모델(6,400 학습)로 교체해서 test 1회
```
dev에서 고른 δ를 그대로 쓰고 임베딩만 교체합니다. 최종 모델은 dev 질문도 학습했으니 dev 점수로 평가하지 마세요. test는 두 번째 줄/세 번째 줄 중 최종 보고에 쓸 것 하나만 근거로 삼으세요(둘 다 보면 test를 두 번 본 셈).


# 오답 정제 파인튜닝: step21 (변형 D1/D2/D3)

어려운 부정 예시에서 "정답으로 표시되진 않았지만 정답 같은 후보"를 빼고 다시 학습합니다 (RocketQA 방식).
정제 기준은 **규칙·모델 기반이며 사람의 독립 판정이 아닙니다**. train 5,400개 질문만 쓰고 dev는 비교에만 씁니다.
- **D1 rule**: 질문 조건(위험등급·상품유형·만기·세제·납입)을 모두 만족하고 정답과 속성이 모두 같은 후보 제외 (풀의 약 31%)
- **D2 ce**: 학습하지 않은 cross-encoder(bge-reranker-v2-m3 그대로)가 가장 낮은 정답 점수 이상으로 매긴 후보 제외
- **D3 both**: 둘 중 하나라도 걸린 후보 제외
- 비교 기준은 기존 **C** (dev 임베딩 단독 NDCG@3 0.289, step5 결합 0.331). 나머지 설정은 C와 같습니다.
- 최종 모델(6,400개 학습)은 이 실험 결과를 보고 따로 정합니다 (`--final-auto`는 A/B/C만 고릅니다).

## A. 파드: 24GB GPU, PyTorch 템플릿, Container Disk 40GB, Volume 60GB. 접속 정보 `<IP>`, `<PORT>`.

## B. 올리기 (맥북, 파일마다 목적지 지정)
```
cd /Users/hyewon/Documents/ChatGPT/finmatch
export IP=<IP> PORT=<PORT>
ssh -p $PORT root@$IP "mkdir -p /workspace/finmatch/{evaluation,experiments/archive,experiments/splits,experiments/out/embeddings/bge-m3-ft,data/processed/v3}"

scp -P $PORT evaluation/evaluation.py root@$IP:/workspace/finmatch/evaluation/
scp -P $PORT experiments/step8_finetune.py experiments/step10_variants.py experiments/step7_aux_eval.py experiments/step4_types.py experiments/step4_type_map.json experiments/requirements_pod.txt root@$IP:/workspace/finmatch/experiments/
scp -P $PORT experiments/archive/step21_denoise.py root@$IP:/workspace/finmatch/experiments/archive/
scp -P $PORT experiments/splits/train_ids.txt experiments/splits/dev_ids.txt root@$IP:/workspace/finmatch/experiments/splits/
scp -P $PORT experiments/out/candidates_baseline_validation.jsonl experiments/out/denoise_pools.jsonl root@$IP:/workspace/finmatch/experiments/out/
scp -P $PORT experiments/out/embeddings/bge-m3-ft/corpus.npy experiments/out/embeddings/bge-m3-ft/validation.npy root@$IP:/workspace/finmatch/experiments/out/embeddings/bge-m3-ft/
scp -P $PORT data/processed/v3/corpus.jsonl data/processed/v3/validation.jsonl data/processed/v3/test.jsonl root@$IP:/workspace/finmatch/data/processed/v3/

ssh -p $PORT root@$IP "find /workspace/finmatch -type f | sort"     # 파일 17개가 보여야 함
```

## C. 실행 (파드 터미널)
```
cd /workspace/finmatch
pip install -r experiments/requirements_pod.txt
# 1) cross-encoder 점수 (질문 5,400개 x 후보 약 57개, 추정 20~40분, 중간에 끊겨도 다시 실행하면 이어서 함)
nohup python -u experiments/archive/step21_denoise.py score > score.log 2>&1 &
tail -f score.log          # "완료 → denoise_ce.jsonl" 이 나올 때까지
# 2) 점검: 정답이 후보보다 높게 매겨지는지(AUC)와 제외 비율
python experiments/archive/step21_denoise.py stats
# 3) 학습 (변형당 약 30~40분 추정, 합 약 2시간)
nohup python -u experiments/step10_variants.py --variants D1,D2,D3 > d.log 2>&1 &
tail -f d.log
```
- 3)의 로그에 `정제: 후보 N개 중 제외 M (...)` 줄이 변형마다 나옵니다.
- stats에서 AUC가 0.5 근처면 cross-encoder 기준(D2, D3)은 믿을 수 없다는 뜻이니 알려 주세요.
- OOM이면 `--mini-batch 8`을 `step10_variants.py`에 붙입니다.

## D. 받기 (맥북)
```
cd /Users/hyewon/Documents/ChatGPT/finmatch
for n in ft-D1 ft-D2 ft-D3; do scp -P $PORT -r root@$IP:/workspace/finmatch/experiments/out/embeddings/$n experiments/out/embeddings/ ; done
scp -P $PORT root@$IP:/workspace/finmatch/experiments/out/finetune_ft-D*_report.json root@$IP:/workspace/finmatch/experiments/out/denoise_ce.jsonl experiments/out/
```
받은 직후 파드를 **Stop 후 Terminate**.

## E. 평가 (맥북)
```
python3 experiments/step6_embed_combine.py dev ft-C ft-D1 ft-D2 ft-D3      # dev 에서 비교 (δ 도 dev 로 선택)
```
test는 보지 않습니다. 좋아지면 이후 순위 모델(11단계)에 넣어 dev 교차검증으로 한 번 더 확인합니다.


# 거짓 부정 제거 파일럿: step29 (변형 D1 규칙 + D4 LLM)

- **D1 rule**: 21단계 규칙 정제 (질문 조건을 모두 만족하고 정답과 속성이 같은 후보를 부정 예시에서 제외). API 비용 없음.
- **D4 llm**: train 500문항의 상위 후보 5개를 Claude (Sonnet 5.5, 프롬프트 v2) 로 판정해 '적합' 을 부정 예시에서 제외 (`step29_llm_negatives.py`, 지금은 git 이력에만 있음, 판정은 맥북에서 미리 끝내고 `denoise_llm.jsonl` 만 올린다).
- 비교 기준은 **C** (dev 임베딩 단독 NDCG@3 0.289). 나머지 설정은 C 와 같다. D4 는 train 의 약 9% 만 정제하므로 차이가 작게 나올 수 있다.

## A. 파드: 24GB GPU, PyTorch 템플릿, Container Disk 40GB, Volume 60GB. 접속 정보 `<IP>`, `<PORT>`.

## B. 올리기 (맥북)
```
cd <finmatch 저장소 루트>
export IP=<IP> PORT=<PORT>
ssh -p $PORT root@$IP "mkdir -p /workspace/finmatch/{evaluation,experiments/archive,experiments/splits,experiments/out/embeddings/bge-m3-ft,data/processed/v3}"

scp -P $PORT evaluation/evaluation.py root@$IP:/workspace/finmatch/evaluation/
scp -P $PORT experiments/step8_finetune.py experiments/step10_variants.py experiments/step7_aux_eval.py experiments/step4_types.py experiments/step4_type_map.json experiments/requirements_pod.txt root@$IP:/workspace/finmatch/experiments/
scp -P $PORT experiments/archive/step21_denoise.py root@$IP:/workspace/finmatch/experiments/archive/
scp -P $PORT experiments/splits/train_ids.txt experiments/splits/dev_ids.txt root@$IP:/workspace/finmatch/experiments/splits/
scp -P $PORT experiments/out/candidates_baseline_validation.jsonl experiments/out/denoise_llm.jsonl root@$IP:/workspace/finmatch/experiments/out/
scp -P $PORT experiments/out/embeddings/bge-m3-ft/corpus.npy experiments/out/embeddings/bge-m3-ft/validation.npy root@$IP:/workspace/finmatch/experiments/out/embeddings/bge-m3-ft/
scp -P $PORT data/processed/v3/corpus.jsonl data/processed/v3/validation.jsonl data/processed/v3/test.jsonl root@$IP:/workspace/finmatch/data/processed/v3/

ssh -p $PORT root@$IP "find /workspace/finmatch -type f | sort"     # 파일 17개
```

## C. 실행 (파드 터미널, 변형당 약 35분)
```
cd /workspace/finmatch
pip install -r experiments/requirements_pod.txt
nohup python -u experiments/step10_variants.py --variants D1,D4 > d.log 2>&1 &
tail -f d.log
```
- 로그의 `정제: 후보 N개 중 제외 M (...)` 줄을 변형마다 확인한다 (D1 은 약 31%, D4 는 1% 안팎이 정상).
- OOM 이면 `--mini-batch 8` 을 붙인다.

## D. 받기 (맥북)
```
for n in ft-D1 ft-D4; do scp -P $PORT -r root@$IP:/workspace/finmatch/experiments/out/embeddings/$n experiments/out/embeddings/ ; done
scp -P $PORT "root@$IP:/workspace/finmatch/experiments/out/finetune_ft-D*_report.json" experiments/out/
```
받은 직후 파드를 **Stop 후 Terminate**.

## E. 평가 (맥북)
```
python3 experiments/step6_embed_combine.py dev ft-C ft-D1 ft-D4        # 원래 라벨, dev 1,000
```
보강 라벨 (dev100) 비교는 후보 파일을 만든 뒤 (git 이력에만 있음) `step28c_eval_augmented.py --tag dev100_sonnet_v2rule --cands ...` 로 본다.
