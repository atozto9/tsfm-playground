# tsfm-playground

`tsfm-playground`는 Chronos-2, TimesFM, 로컬 커스텀 adapter 같은 시계열 foundation model을 같은 웹 인터페이스에서 실험하기 위한 플레이그라운드다.

첫 라운드 구현은 실제 모델 다운로드를 기본값으로 만들지 않고, `fake` backend로 API와 UI가 바로 동작하는 실행 골격을 제공한다. Chronos-2/TimesFM/custom backend는 같은 `ForecastBackend` 계약 뒤에 붙도록 경계를 잡아두었다.

## 설치

필수 도구:

- Python 3.10+

권장 도구:

- [`uv`](https://docs.astral.sh/uv/)

서버에 `uv`가 없으면 먼저 설치한다. 시스템 Python에 직접 설치하기보다 사용자
site 또는 가상환경 안에 설치하는 것을 권장한다.

```bash
python -m pip install --user uv
# PATH 설정이 안 된 환경에서는 아래처럼 실행할 수 있다.
python -m uv --version
```

개발/테스트 의존성까지 설치한다.

```bash
uv sync --extra dev
```

Chronos-2를 실제로 실행하려면 opt-in extra를 함께 설치한다.

```bash
uv sync --extra dev --extra chronos2
```

Chronos-2와 Qwen3.5 로컬 LLM을 함께 데모하려면 main venv에는 `llm` extra만
추가한다. `configs/chronos2-qwen-local.yaml`은 Chronos-2 forecast를 별도
`uv run --isolated` subprocess에서 실행해서 Chronos-2가 요구하는
`transformers<5`와 Qwen3.5가 요구하는 `transformers>=5.2` 충돌을 피한다.

```bash
uv sync --extra dev --extra llm
```

### uv 없이 pip만 사용하는 경우

서버 정책상 `uv` 설치가 어렵다면 표준 venv와 pip로도 실행할 수 있다.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Chronos-2까지 설치하려면 extra를 함께 설치한다.

```bash
python -m pip install -e ".[dev,chronos2]"
```

Chronos-2 + Qwen3.5 LLM demo config를 실행하려면:

```bash
python -m pip install -e ".[dev,llm]"
```

## 실행

### 기본 실행: fake backend

모델 파일이나 네트워크 다운로드 없이 UI/API를 확인할 수 있다.

```bash
uv run tsfm-playground --host 127.0.0.1 --port 7860
```

브라우저에서 `http://127.0.0.1:7860/`에 접속한다.

기본 `configs/default.yaml`은 `fake` backend를 사용하므로 모델 파일이나 네트워크 다운로드가 필요 없다.

### Chronos-2 실행

`configs/chronos2-local.yaml`은 `chronos2-amazon`을 active model로 두고,
`fake` baseline도 selector에 남겨둔다. Chronos-2 모델은 서버 시작 시점이 아니라
forecast를 처음 실행할 때 lazy load된다.

```bash
uv run tsfm-playground --config configs/chronos2-local.yaml --host 127.0.0.1 --port 7860
```

이 config는 Hugging Face 모델 ID `amazon/chronos-2` 사용을 명시적으로 허용한다.
로컬 캐시에 모델이 없으면 첫 forecast 시점에 adapter가 다운로드를 시도할 수 있다.

### Chronos-2 + Qwen LLM 실행

`configs/chronos2-qwen-local.yaml`은 forecast model selector를
`amazon/chronos-2` 전용으로 두고, 전력 usecase 설명 생성을 `Qwen/Qwen3.5-0.8B`
Transformers provider로 연결한다. Qwen3.5는 main server venv에서
`transformers>=5.2,<5.3`로 실행하고, Chronos-2 forecast는 isolated subprocess가
`chronos-forecasting==2.2.2`와 `transformers==4.57.6`을 사용한다.
기본 LLM device는 `auto`라서 CUDA가 있으면 `cuda`, Apple MPS가 있으면 `mps`,
둘 다 없으면 CPU 기본 로딩을 사용한다. CUDA 서버에서 GPU 사용을 강제 검증하려면
config의 `llm.device`를 `cuda`로 바꾼다.
Qwen이 `flash-linear-attention` 또는 `causal-conv1d` fast path 경고를 출력하면
기능은 계속 동작하지만 torch fallback으로 느릴 수 있다. GPU 서버에서는 먼저
CUDA PyTorch가 잡히는지 확인한 뒤 fast path 패키지를 같은 uv 환경에 추가한다.

```bash
uv run python - <<'PY'
import torch
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
PY

# If CUDA is false, install a CUDA-enabled PyTorch wheel that matches the server.
# Pick the exact CUDA index from https://pytorch.org/get-started/locally/.
uv pip install -U torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

uv pip install flash-linear-attention causal-conv1d
```

```bash
uv run tsfm-playground --config configs/chronos2-qwen-local.yaml --host 127.0.0.1 --port 8017
```

LLM은 `raw.llm_prompt` JSON을 한국어 설명으로 바꾸는 역할만 한다. 전력 사용량,
누진 구간, 예상 전기요금 계산은 서버의 deterministic tariff 계산이 먼저 수행한다.
로컬 smoke 기준으로 Qwen3.5의 `qwen3_5` architecture는 `transformers 5.2.0`부터
인식되지만, Chronos-2는 `transformers 5.x`에서 평균선에 가까운 품질 저하가 발생해
격리 실행이 필요하다.
Qwen 설명 생성은 텍스트만 입력하므로 `text-generation` 경로를 사용한다. 모델 파일을
이미 캐시한 서버에서 요청마다 Hugging Face metadata 확인이 느리면 `HF_HUB_OFFLINE=1`을
설정해 로컬 캐시만 사용한다.

기본 LLM 로딩은 양자화하지 않는다. CUDA 서버에서 메모리를 줄이고 싶으면 같은 환경에
bitsandbytes/accelerate를 설치한 뒤 config의 `llm_options.quantization`을 켠다.

```bash
uv pip install bitsandbytes accelerate
```

```yaml
llm:
  llm_options:
    task: text-generation
    torch_dtype: auto
    quantization: 8bit
```

끄려면 `quantization` 줄을 지우거나 `quantization: none`으로 둔다. 8bit 로딩은
Transformers의 `BitsAndBytesConfig(load_in_8bit=True)`와 `device_map="auto"`를 사용하며,
quantized model에는 별도의 `model.to(...)`를 호출하지 않는다.

### 헬스체크

```bash
curl http://127.0.0.1:7860/api/health
```

## 로컬 모델/라이브러리 연결

모델 라이브러리를 pip dependency로 고정하지 않고, config에서 path를 주입할 수 있다.

```yaml
models:
  - id: "local-timesfm"
    label: "Local TimesFM"
    backend: timesfm
    library_path: "../my-timesfm-fork/src"
    model_path: "/models/timesfm-2.5"
    preload: false
    allow_remote_download: false
```

완전히 커스텀한 adapter도 `module:ClassName` 형식으로 연결한다.

```yaml
models:
  - id: "custom-forecast"
    label: "Custom forecast adapter"
    backend: custom
    library_path: "../my-model-package/src"
    adapter_class: "my_pkg.playground:MyForecastAdapter"
    model_path: "/models/custom"
    preload: false
```

custom adapter는 `load(config)`, `forecast(request)`, `info()` 메서드를 구현하면 된다. `forecast()`는 `ForecastResponse` 또는 같은 shape의 dict를 반환할 수 있다.

## Context 선택

Forecast UI는 입력 시계열 전체(`Full`), 마지막 N개(`Last N`), 또는 0-based `[start, end)` 구간(`Range`)을 context로 보낼 수 있다. `Range` 모드에서는 숫자 입력과 입력 차트 선택이 같은 `start_index`/`end_index` 요청 메타데이터로 정규화된다. Quantiles는 직접 입력 대신 80%/90%/60% band와 median-only preset 중에서 선택한다. `Target column`은 adapter 내부 dataframe 컬럼명이라 일반 입력 흐름에서는 기본값 `value`를 그대로 쓴다.

`Range` context가 원본 시계열의 중간까지만 사용되면, 결과 차트는 forecast horizon과 겹치는 이후 실제값을 `GT` trace로 함께 표시한다. 이 trace는 모델 요청에는 포함되지 않은 holdout 구간이며, raw JSON 응답은 backend 결과 그대로 유지된다.

## Usecase 데모

상단 `Usecase Scenario` 패널은 데모용으로 세 가지 시나리오를 제공한다.

- `재실/비재실 판단`: frozen 시계열 인코더 임베딩 + 소형 순환 점유/이벤트 헤드로 재실/비재실과 입실·퇴실을 추정하는 classification
- `전력 사용량 및 누진세 리스크`: 기존 forecast backend 결과, 주택용 누진 구간 계산, 예상 청구액, LLM 설명용 JSON prompt를 결합한 forecasting
- `이상온도 탐지`: 온도 시계열의 robust anomaly detection

### 재실/비재실 (occupancy) usecase

`재실/비재실 판단`은 frozen 시계열 인코더(Chronos-2) 임베딩과 소형 순환 점유/이벤트 헤드를 결합해
재실 확률(`p_occupy`)과 입실·퇴실 이벤트를 추정한다. 디코드 모드는 `door_reset`(기본, 배포-정합),
`rolling`, `uniform`이며 `teacher`/`trivial`은 GT를 누설하는 참고용이라 기본값이나 품질 근거로 쓰지
않는다 -- 체크포인트 품질은 항상 honest `door_reset` AUROC로 판단한다.

- **replay (기본, 모델 불필요):** 패키지된 예시 아티팩트(`occupancy_demo_artifacts/house_0000/`)의
  precomputed `.parquet`를 pure-pandas로 읽는다. torch/네트워크/모델 파일이 필요 없어
  `uv sync --extra dev`만으로 실행되고 테스트가 통과한다.
  서버는 **`bash scripts/run_occupancy.sh replay`** 로 띄운다 — 런처가 `space_live/occupancy_env.sh`를
  source 해 `TSFM_OCC_ARTIFACTS_DIR`(서빙할 빌드 아티팩트 `house_0000` 경로)와 인터프리터를 자동 설정한다.
  런처 없이 직접 띄울 때는 `TSFM_OCC_ARTIFACTS_DIR=<house_0000 아티팩트 경로> PYTHONPATH=src python -m
  tsfm_playground --config configs/occupancy-replay.yaml --host 0.0.0.0 --port 7860` 로 실행한다(이 변수를
  설정하지 않으면 패키지된 익명 예시 아티팩트를 서빙한다).
- **live (config-gated):** `uv sync --extra dev --extra occupancy`로 extra를 설치하고 config의
  `occupancy.ckpt_path` + 로컬 Chronos-2 스냅샷(`HF_HUB_OFFLINE=1`)을 지정하면 실데이터로 실행된다.
  센서 capability 토글은 캐시된 임베딩을 재풀링할 뿐 Chronos를 재임베드하지 않는다.

UI에서 capability 체크박스와 decode 셀렉트를 바꾸면 `/api/usecases/occupancy_classification/infer`로
다시 요청해 차트(GT 배경 밴드 + `p_occupy` 라인 + 이벤트 패널)를 갱신한다.

각 시나리오는 `Load Data`로 demo series를 주입하고 `Run Usecase`로 실행한다.
결과는 label, confidence, metrics, events, text description, raw JSON으로 표시된다.
기본 화면은 `power_real` demo로 시작하며, `/Users/atoz/2026-phase-2/power_forecast_v1_20260604/datasets/kepco_personal/house_user_daily.csv`의 `2025-01-01`~`2026-04-24` 일별 kWh 구간을 사용한다.
전력요금/누진세 계산은 긴 context 전체를 합산하지 않고 `model_options.tariff.current_day` 기준 마지막 청구월 tail window만 사용한다.
LLM provider가 비활성화되었거나 로드에 실패하면 text description은 deterministic demo 설명으로 유지된다.
LLM provider가 활성화되면 같은 응답 필드를 LLM 생성 설명으로 교체하고, raw JSON의 `llm.status`에 `generated` 또는 `fallback` 상태를 남긴다.
UI의 `Run Usecase`는 가능한 경우 `/api/usecases/{usecase_id}/run/stream`을 사용한다.
전력 usecase는 forecast, 요금 계산, deterministic 결과를 먼저 표시한 뒤 LLM 생성 문장을
`llm_delta` 이벤트로 실시간 갱신한다. streaming을 지원하지 않는 브라우저에서는 기존
`/api/usecases/{usecase_id}/run` JSON endpoint로 fallback한다.
LLM 설명에 포함된 제한적 Markdown(`**bold**`, inline code, 줄바꿈, bullet/numbered line)은
프론트에서 안전한 DOM 노드로 렌더링한다.
전력 usecase의 `누진 구간` metric label은 hover/focus tooltip으로 해당 월/계절의
1단계, 2단계, 3단계 구간 기준과 단가를 보여준다.
전력 시나리오는 raw JSON에 `usage`, `bill`, `risk_flags`, `llm_prompt`를 포함한다.
`llm_prompt.user.facts`는 현재 누적 사용량, forecast 기반 월말 예측 사용량, 구간별 kWh/단가/금액, 기본요금, 기후환경요금, 연료비조정요금, 부가세, 전력산업기반기금, 예상 청구액을 담는다.
LLM은 이 JSON 사실을 설명 문장으로 바꾸는 역할만 맡고, 요금 계산은 서버에서 먼저 끝낸다.
요금 옵션은 request의 `model_options.tariff`로 조정한다.

```json
{
  "tariff": {
    "voltage": "low",
    "year": 2026,
    "month": 4,
    "current_day": 24,
    "days_in_month": 30,
    "climate_rate_krw_per_kwh": 9,
    "fuel_adjustment_rate_krw_per_kwh": 5
  }
}
```

## Input Series 패널

입력 패널은 source toolbar, add/edit drawer, series manager, preview chart로 나뉜다. `New`는 수동 입력 drawer를 열고, `Paste`/`Upload`/`Wave`는 시리즈를 바로 추가한다.

입력 시계열은 리스트의 `Edit` 버튼으로 이름과 값을 다시 편집할 수 있다. drawer의 `Text` 모드는 숫자 값을 직접 편집하고, `Draw` 모드는 지정한 length/min/max 기준으로 그린 선을 numeric values로 resample해 같은 textarea draft에 반영한다. 기존 draft 길이와 draw length가 같으면 `Whole`도 stroke가 지나간 index만 patch하므로 점 하나는 가까운 index 하나만 바꾼다. `Focus` scope는 전체 series overview에서 brush로 수정 구간을 고르고, 확대된 edit canvas에 다시 그린 값만 해당 `[start, end)` span 안에서 patch한다. Start/End 입력은 정밀 보정용 fallback이며, 실제 series 변경은 `Save Series`에서만 확정된다. 값 개수가 유지되는 편집은 업로드에서 온 timestamp를 보존하고, 길이가 바뀌면 timestamp를 제거해 값/시간축 불일치를 피한다.

## API 요약

| Method | Path | 용도 |
|---|---|---|
| `GET` | `/api/health` | 헬스체크 |
| `GET` | `/api/info` | 현재 session의 backend/model 상태 |
| `GET` | `/api/models` | 선택 가능한 모델 목록 |
| `POST` | `/api/switch` | 현재 session의 모델 선택 |
| `POST` | `/api/parse-file` | 업로드 파일을 시계열 후보로 파싱 |
| `POST` | `/api/forecast` | 예측 실행 |
| `GET` | `/api/usecases` | 데모 유스케이스 목록 |
| `POST` | `/api/usecases/{usecase_id}/run` | 데모 유스케이스 실행 |

## 테스트

```bash
uv run pytest tests/ -q
node --test tests_js/*.test.js
uv run ruff check .
```

테스트는 실제 Chronos-2/TimesFM 모델을 로드하지 않고 `fake` backend만 사용한다.
