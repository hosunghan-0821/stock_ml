# make_model.py
# ───────────────────────────────────────────────────────────
# 1) 데이터 로드 → 2) 전처리 정의 → 3) 모델 튜닝 → 4) 홀드아웃 평가
# 5) 블렌딩 → 6) 모델 저장 → 7) 중요도 시각화 → 8) 새 샘플 예측
# ───────────────────────────────────────────────────────────
import logging
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold, GroupShuffleSplit, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

# ================== 로깅 설정 ==================
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ================== CONFIGURATION ==================
# ── 파일 및 경로
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "pullback_dataset.csv"
MODEL_FILENAME = BASE_DIR / "pullback_blend.pkl"

# ── 모델링 설정
RANDOM_SEED = 42
KFOLD_SPLITS = 5
HOLDOUT_TEST_SIZE = 0.2

# ── 데이터 컬럼 설정
TARGET_COLUMN = "조정폭(%)"
GROUP_COLUMN = "티커"
DROP_COLUMNS = [
    "조정폭(%)", "티커", "종목명", "1차고점일",
    "고점→저점_경과거래일", "고점→반등_경과거래일", "저점→반등_경과일",
    "VIX점수(1~10)", "RSI점수(1~10)", "시가총액"
]
NUMERICAL_COLUMNS = [
    "1차파동수익률(%)", "1차파동거래대금배율", "재료강도", "시황",
    "상승파동일수", "시가총액 대비 메인 거래대금","메인 매물대 상단 고점대비(%)","메인 매물대 하단 고점대비(%)"
]
CATEGORICAL_COLUMNS = []

# ── 시각화 설정
plt.rcParams.update({"font.family": "AppleGothic", "axes.unicode_minus": False})


def load_data(path: Path) -> pd.DataFrame:
    """CSV 파일에서 데이터를 로드하고 기본 정보를 로깅합니다."""
    logging.info(f"데이터 로딩 시작: {path}")
    df = pd.read_csv(path, parse_dates=["1차고점일"])
    logging.info(f"총 {len(df)}행의 데이터 로드 완료.")
    logging.debug(f"컬럼 목록: {list(df.columns)}")
    return df


def get_preprocessor(num_cols: list, cat_cols: list) -> ColumnTransformer:
    """수치형 및 범주형 컬럼을 위한 전처리기 파이프라인을 생성합니다."""
    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ])


def train_and_tune_model(X: pd.DataFrame, y: pd.Series, pipeline: Pipeline, param_grid: dict, cv) -> Pipeline:
    """GridSearchCV를 사용하여 모델을 학습하고 최적의 파라미터를 찾습니다."""
    model_name = pipeline.steps[-1][0]
    logging.info(f"'{model_name}' 모델 튜닝 시작...")

    grid_search = GridSearchCV(
        pipeline, param_grid,
        cv=cv, scoring="neg_mean_absolute_error",
        n_jobs=-1, verbose=0  # 로그가 많아지므로 verbose는 0으로 조정
    ).fit(X, y)

    logging.info(f"[{model_name.upper()}] CV MAE: {-grid_search.best_score_:.4f}")
    logging.info(f"[{model_name.upper()}] 최적 파라미터: {grid_search.best_params_}")

    return grid_search.best_estimator_


def display_feature_importance(model: Pipeline):
    """학습된 모델의 피처 중요도를 계산하고 출력합니다."""
    model_step_name = model.steps[-1][0]
    native_model = model.named_steps[model_step_name]

    if hasattr(native_model, "feature_importances_"):
        importances = native_model.feature_importances_
        title_base = f"{model_step_name.upper()} Feature Importance"
    else:
        logging.warning("이 모델은 피처 중요도를 지원하지 않습니다.")
        return

    # 전처리 단계에서 피처 이름 가져오기
    preprocessor = model.named_steps["prep"]
    feature_names = preprocessor.get_feature_names_out()

    N = min(10, len(importances))
    top_idx = np.argsort(importances)[-N:][::-1]
    feat_nm = [feature_names[i] for i in top_idx]
    feat_sc = importances[top_idx]

    w_feat = max(len(f) for f in feat_nm) if feat_nm else 0
    w_rank = len(str(N))
    border = "-" * (w_feat + 20)

    logging.info(f"\n{border}\n{title_base} (Top {N})\n{'Rank':>{w_rank}}  {'Feature'.ljust(w_feat)}  Importance")
    for r, (f, s) in enumerate(zip(feat_nm, feat_sc), 1):
        logging.info(f"{r:>{w_rank}}  {f.ljust(w_feat)}  {s:>10.4f}")
    logging.info(border)


def main():
    """메인 실행 함수"""
    # 1. 데이터 로드 및 분리
    df = load_data(DATA_PATH)
    X = df.drop(columns=DROP_COLUMNS)
    y = df[TARGET_COLUMN].values.ravel()
    groups = df[GROUP_COLUMN]

    # 2. 전처리기 및 K-Fold 정의
    preprocessor = get_preprocessor(NUMERICAL_COLUMNS, CATEGORICAL_COLUMNS)
    kfold = KFold(n_splits=KFOLD_SPLITS, shuffle=True, random_state=RANDOM_SEED)

    # 3. 모델 파이프라인 및 파라미터 그리드 정의
    rf_pipe = Pipeline([("prep", preprocessor), ("rf", RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=-1))])
    param_rf = {"rf__n_estimators": [400, 600, 800], "rf__max_depth": [None, 10, 20]}

    xgb_pipe = Pipeline([("prep", preprocessor), ("xgb", XGBRegressor(objective="reg:squarederror", random_state=RANDOM_SEED, n_jobs=-1))])
    param_xgb = {
        "xgb__n_estimators": [400, 700], "xgb__learning_rate": [0.05, 0.1],
        "xgb__max_depth": [3, 5], "xgb__subsample": [0.6, 0.8, 1.0],
        "xgb__colsample_bytree": [0.6, 0.8, 1.0]
    }

    # 4. 모델 튜닝
    best_rf = train_and_tune_model(X, y, rf_pipe, param_rf, kfold)
    best_xgb = train_and_tune_model(X, y, xgb_pipe, param_xgb, kfold)

    # 5. 홀드아웃 평가 및 블렌딩
    logging.info("홀드아웃 평가 및 블렌딩 시작...")
    gss = GroupShuffleSplit(test_size=HOLDOUT_TEST_SIZE, n_splits=1, random_state=RANDOM_SEED)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    best_rf.fit(X_train, y_train)
    best_xgb.fit(X_train, y_train)

    pred_rf = best_rf.predict(X_test)
    pred_xgb = best_xgb.predict(X_test)

    mae_rf = mean_absolute_error(y_test, pred_rf)
    mae_xgb = mean_absolute_error(y_test, pred_xgb)
    logging.info(f"[Hold-out] RF  MAE: {mae_rf:.4f}")
    logging.info(f"[Hold-out] XGB MAE: {mae_xgb:.4f}")

    alphas = np.linspace(0.05, 0.95, 19)
    mae_list = [mean_absolute_error(y_test, a * pred_xgb + (1 - a) * pred_rf) for a in alphas]

    alpha_best = float(alphas[np.argmin(mae_list)])
    y_pred_blend = alpha_best * pred_xgb + (1 - alpha_best) * pred_rf
    mae_blend = mean_absolute_error(y_test, y_pred_blend)

    logging.info(f"최적 블렌딩 Alpha: {alpha_best:.2f}")
    logging.info(f"[Hold-out] Blended MAE: {mae_blend:.4f}")

    # 6. 모델 저장
    blend_obj = {"xgb": best_xgb, "rf": best_rf, "alpha": alpha_best}
    joblib.dump(blend_obj, MODEL_FILENAME)
    logging.info(f"블렌딩 모델 저장 완료 -> {MODEL_FILENAME}")

    # 7. 피처 중요도 출력 (동적 선택)
    if alpha_best >= 0.5:
        logging.info("XGBoost의 피처 중요도를 출력합니다 (가중치 >= 50%)")
        display_feature_importance(best_xgb)
    else:
        logging.info("Random Forest의 피처 중요도를 출력합니다 (가중치 > 50%)")
        display_feature_importance(best_rf)

    # 8. 샘플 예측
    logging.info("저장된 모델로 샘플 예측 수행...")
    sample = pd.DataFrame([
        {
            "1차파동수익률(%)": 15.3, "1차파동거래대금배율": 2.1, "재료강도": 5,
            "시황": 7, "상승파동일수": 8, "시가총액 대비 메인 거래대금": 1.8,"메인 매물대 상단 고점대비(%)": 10, "메인 매물대 하단 고점대비(%)":20
        }
    ])

    loaded_model = joblib.load(MODEL_FILENAME)
    pred = (
        loaded_model["alpha"] * loaded_model["xgb"].predict(sample) +
        (1 - loaded_model["alpha"]) * loaded_model["rf"].predict(sample)
    )
    logging.info(f"샘플 데이터 예측 조정폭: {pred[0]:.2f} %")


if __name__ == "__main__":
    main()