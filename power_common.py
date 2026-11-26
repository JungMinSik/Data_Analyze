"""전력수요 예측 프로젝트 공용 함수.

02_EDA, 03_모델링, 04_평가_해석 노트북이 같은 방식으로 데이터를 불러오도록
불러오기, 결측 보간, 달력 변수, 그래프 설정을 한곳에 모았다.
"""
from pathlib import Path

import holidays
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed" / "power_weather_hourly.csv.gz"
FIG = ROOT / "output" / "figures"
MET = ROOT / "output" / "metrics"
FIG.mkdir(parents=True, exist_ok=True)
MET.mkdir(parents=True, exist_ok=True)

# 그래프 색 (계열 순서 고정)
C = {
    "blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a",
    "yellow": "#eda100", "violet": "#6250d6", "gray": "#8a8984",
}

# 구간 정의 (EDA 02에서 근거 확인)
HDD_BASE = 15.0     # 난방도 기준온도 (02 EDA 5절: 수요 지수 설명력 최대)
CDD_BASE = 20.0     # 냉방도 기준온도
HOT_DAY_MAX = 30.0   # 폭염일: 인구가중 일최고기온 30℃ 이상
COLD_DAY_MIN = -7.0  # 한파일: 인구가중 일최저기온 -7℃ 이하
SEASON = {12: "겨울", 1: "겨울", 2: "겨울", 3: "봄", 4: "봄", 5: "봄",
          6: "여름", 7: "여름", 8: "여름", 9: "가을", 10: "가을", 11: "가을"}


def set_plot_style():
    """한글 폰트(Windows: 맑은 고딕)와 기본 스타일."""
    for path in font_manager.findSystemFonts():
        low = path.lower()
        if "malgun" in low or "notosanscjk" in low or "nanumgothic" in low:
            try:
                font_manager.fontManager.addfont(path)
            except Exception:
                pass
    names = {f.name for f in font_manager.fontManager.ttflist}
    for n in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"]:
        if n in names:
            plt.rcParams["font.family"] = n
            break
    plt.rcParams.update({
        "axes.unicode_minus": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
        "lines.linewidth": 2, "figure.dpi": 100,
        "savefig.dpi": 150, "savefig.bbox": "tight",
    })


def add_calendar(df):
    """날짜 기준 달력 변수. '날짜'는 전력 파일의 날짜(24시는 전날로 묶임)."""
    d = df["날짜"]
    years = range(d.dt.year.min(), d.dt.year.max() + 1)
    try:
        kr = holidays.KR(years=years, language="ko")
    except Exception:
        kr = holidays.KR(years=years)
    uniq = pd.Series(d.unique())
    name = dict(zip(uniq, uniq.map(lambda x: kr.get(x.date()))))
    hol_name = d.map(name)

    df["연도"] = d.dt.year
    df["월"] = d.dt.month
    df["요일"] = d.dt.dayofweek          # 0=월 … 6=일
    df["계절"] = df["월"].map(SEASON)
    df["공휴일"] = hol_name.notna().astype(int)
    df["명절"] = hol_name.fillna("").str.contains("설날|추석|Korean New Year|Chuseok").astype(int)
    df["주말"] = (df["요일"] >= 5).astype(int)
    df["휴일"] = ((df["공휴일"] == 1) | (df["주말"] == 1)).astype(int)
    df["날유형"] = np.select(
        [df["명절"] == 1, df["공휴일"] == 1, df["요일"] == 6, df["요일"] == 5],
        ["명절", "공휴일", "일요일", "토요일"], default="평일")
    return df


def load_hourly():
    """통합 데이터 + 결측 보간 + 달력 변수."""
    df = pd.read_csv(DATA, parse_dates=["일시", "날짜"])
    wcols = [c for c in df.columns if c.startswith(("가중_", "기온_"))]
    df = df.set_index("일시")
    # 기상 결측은 최대 몇 시간 연속이라 앞뒤 값으로 시간 선형 보간
    df[wcols] = df[wcols].interpolate(method="time", limit=12, limit_direction="both")
    df = df.reset_index()
    return add_calendar(df)


def daily_table(df):
    """일 단위 요약: 수요 평균·최대, 인구가중 기온 평균·최고·최저."""
    g = df.groupby("날짜")
    day = pd.DataFrame({
        "수요평균": g["수요"].mean(), "수요최대": g["수요"].max(),
        "기온평균": g["가중_ta"].mean(), "기온최고": g["가중_ta"].max(),
        "기온최저": g["가중_ta"].min(),
        "연도": g["연도"].first(), "월": g["월"].first(), "요일": g["요일"].first(),
        "공휴일": g["공휴일"].first(), "명절": g["명절"].first(),
        "휴일": g["휴일"].first(), "날유형": g["날유형"].first(),
    })
    day["폭염일"] = (day["기온최고"] >= HOT_DAY_MAX).astype(int)
    day["한파일"] = (day["기온최저"] <= COLD_DAY_MIN).astype(int)
    return day


def savefig(fig, name):
    fig.savefig(FIG / f"{name}.png")


# ---------------------------------------------------------------- 특성 생성
# 하루 전 예측: D일 24시간을 D-1일에 예측. 수요는 48시간 이상 지난 값만 사용.
LAG_HOURS = [48, 72, 168, 336]
CAL_FEATURES = ["시", "요일", "월", "연중일_sin", "연중일_cos", "공휴일", "명절", "주말",
                "휴일", "전날휴일", "다음날휴일", "휴일_1주전"]
WEATHER_FEATURES = ["가중_ta", "가중_hm", "가중_ws", "가중_rn", "가중_icsr",
                    "난방도", "냉방도", "일최고기온", "일최저기온", "일평균기온"]
LAG_FEATURES = [f"수요_lag{h}" for h in LAG_HOURS] + ["수요_D2_D8_같은시각평균"]
FEATURES = CAL_FEATURES + WEATHER_FEATURES + LAG_FEATURES
TARGET = "수요"


def build_features(df):
    """모델 입력 특성. 기상은 D일 실측값(= 예보가 정확하다는 가정)."""
    df = df.sort_values("일시").reset_index(drop=True).copy()
    s = df.set_index("일시")["수요"]
    # 시간 간격이 빠짐없이 1시간인지 확인 (shift가 정확히 N시간 전이 되도록)
    assert (df["일시"].diff().dropna() == pd.Timedelta(hours=1)).all()
    for h in LAG_HOURS:
        df[f"수요_lag{h}"] = s.shift(h).values
    df["수요_D2_D8_같은시각평균"] = np.mean([s.shift(24 * k).values for k in range(2, 9)], axis=0)

    doy = df["날짜"].dt.dayofyear
    df["연중일_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["연중일_cos"] = np.cos(2 * np.pi * doy / 365.25)
    hol = df.groupby("날짜")["휴일"].first()
    df["전날휴일"] = df["날짜"].map(hol.shift(1)).fillna(0).astype(int)
    df["다음날휴일"] = df["날짜"].map(hol.shift(-1)).fillna(0).astype(int)
    df["휴일_1주전"] = df["날짜"].map(hol.shift(7)).fillna(0).astype(int)

    df["난방도"] = np.maximum(HDD_BASE - df["가중_ta"], 0)
    df["냉방도"] = np.maximum(df["가중_ta"] - CDD_BASE, 0)
    g = df.groupby("날짜")["가중_ta"]
    df["일최고기온"] = g.transform("max")
    df["일최저기온"] = g.transform("min")
    df["일평균기온"] = g.transform("mean")

    df["폭염일"] = (df["일최고기온"] >= HOT_DAY_MAX).astype(int)
    df["한파일"] = (df["일최저기온"] <= COLD_DAY_MIN).astype(int)
    return df.dropna(subset=LAG_FEATURES).reset_index(drop=True)


def split_years(df, train=(2013, 2023), valid=2024, test=2025):
    y = df["연도"]
    return (df[(y >= train[0]) & (y <= train[1])], df[y == valid], df[y == test])


def metrics(y, p):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    y, p = np.asarray(y), np.asarray(p)
    return {"MAPE": np.mean(np.abs((y - p) / y)) * 100,
            "MAE": mean_absolute_error(y, p),
            "RMSE": mean_squared_error(y, p) ** 0.5,
            "R2": r2_score(y, p)}


SEGMENTS = {
    "전체": lambda d: np.ones(len(d), bool),
    "평일": lambda d: (d["휴일"] == 0).values,
    "폭염일": lambda d: (d["폭염일"] == 1).values,
    "한파일": lambda d: (d["한파일"] == 1).values,
    "공휴일(명절 제외)": lambda d: ((d["공휴일"] == 1) & (d["명절"] == 0)).values,
    "명절": lambda d: (d["명절"] == 1).values,
}


def segment_mape(d, pred):
    """구간별 MAPE와 일수."""
    rows = {}
    for name, f in SEGMENTS.items():
        m = f(d)
        y = d["수요"].values[m]
        rows[name] = {"MAPE": np.mean(np.abs((y - np.asarray(pred)[m]) / y)) * 100,
                      "일수": d.loc[m, "날짜"].nunique()}
    return pd.DataFrame(rows).T
