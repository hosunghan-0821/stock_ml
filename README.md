# Pullback ML API

주식 시장의 "눌림목(pullback)" 현상을 예측하는 머신러닝 API 프로젝트입니다. 특정 종목의 상승 구간 정보를 바탕으로 예상 조정폭과 조정 기간을 예측하는 기능을 제공합니다.

## 주요 기능

- **RESTful API**: FastAPI를 사용하여 예측 모델을 API로 제공합니다.
- **머신러닝 모델**: XGBoost와 RandomForest 모델을 블렌딩하여 예측 정확도를 높였습니다.
- **데이터 소스**: `pykrx` (국내 주식)와 `yfinance` (해외 주식)를 통해 데이터를 수집합니다.
- **자동화 파이프라인**: 데이터 전처리, 모델 학습, API 실행까지의 전체 과정을 스크립트로 자동화했습니다.

## API 엔드포인트

### `/predict/rise`

지정된 종목과 상승 구간에 대한 조정폭(%)과 예상 조정 가격을 예측합니다.

-   **URL**: `/predict/rise`
-   **Method**: `POST`
-   **인증**: Basic Auth
-   **Request Body**:

    ```json
    {
      "ticker": "005930",
      "market": "KRX",
      "start_date": "2023-01-01",
      "end_date": "2023-03-01",
      "material_strength": 3
    }
    ```

-   **Example Request (cURL)**:

    ```bash
    curl -X POST "http://127.0.0.1:8000/predict/rise" \
    -u "username:password" \
    -H "Content-Type: application/json" \
    -d '{
      "ticker": "005930",
      "market": "KRX",
      "start_date": "2023-01-01",
      "end_date": "2023-03-15",
      "material_strength": 3
    }'
    ```

-   **Success Response**:

    ```json
    {
        "inputs": {
            "ticker": "005930",
            "market": "KRX",
            "start_date": "2023-01-01",
            "end_date": "2023-03-15",
            "material_strength": 3
        },
        "name": "삼성전자",
        "predicted_adjust_pct": 10.5,
        "predicted_adjust_price": 62000
    }
    ```

## 프로젝트 구조

```
.
├── app/                # FastAPI 애플리케이션 소스 코드
│   ├── model/          # 머신러닝 모델, 전처리 관련 스크립트
│   ├── routers/        # API 라우터 (엔드포인트) 정의
│   ├── main.py         # FastAPI 앱 초기화 및 실행
│   ├── auth.py         # 인증 관련 로직
│   └── ...
├── logs/               # 파이프라인 실행 로그
├── run_all.sh          # 전체 파이프라인 실행 스크립트
├── run_api.sh          # API 서버 실행 스크립트
├── pyproject.toml      # 프로젝트 의존성 및 메타데이터
└── README.md           # 프로젝트 설명 파일
```
