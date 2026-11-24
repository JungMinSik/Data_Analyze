"""STEP 1. 전력수요(2013~2025)와 기상(8개 도시 ASOS)을 시간 단위로 통합한다.
입력: data/raw/한국전력거래소_시간별 전국 전력수요량_*.csv (CP949), data/raw/asos/*.csv
출력: data/processed/power_2013_2025.csv.gz, data/processed/power_weather_hourly.csv.gz, output/01_통합_요약.txt
"""
import glob, os
import numpy as np, pandas as pd

os.makedirs('data/processed', exist_ok=True); os.makedirs('output', exist_ok=True)
log = []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s); log.append(s)

# 1) 전력: 20201231 파일에 2013~2020 전부 포함, 20211130은 20211231의 부분집합이라 제외
files = [f for f in sorted(glob.glob('data/raw/한국전력거래소_시간별 전국 전력수요량_*.csv')) if '20211130' not in f]
w = pd.concat([pd.read_csv(f, encoding='cp949').dropna(how='all') for f in files], ignore_index=True)
w['날짜'] = pd.to_datetime(w['날짜'])
say('전력 파일:', [os.path.basename(f) for f in files])
say('중복 날짜:', w['날짜'].duplicated().sum())
w = w.drop_duplicates('날짜').sort_values('날짜')
missing = pd.date_range(w['날짜'].min(), w['날짜'].max()).difference(w['날짜'])
say('기간:', w['날짜'].min().date(), '~', w['날짜'].max().date(), '| 일수', len(w), '| 누락일', len(missing))
p = w.melt(id_vars='날짜', var_name='시', value_name='수요')
p['시'] = p['시'].str.replace('시', '').astype(int)                  # 1~24시 = 구간 끝 시각
p['일시'] = p['날짜'] + pd.to_timedelta(p['시'], unit='h')            # 24시 → 다음날 0시
p = p.sort_values('일시')[['일시', '날짜', '시', '수요']].reset_index(drop=True)
say('전력 시간 수:', len(p), '| 결측', p['수요'].isna().sum(), '| 0 이하', (p['수요'] <= 0).sum())
p[['일시', '수요']].to_csv('data/processed/power_2013_2025.csv.gz', index=False, compression='gzip')

# 2) 기상: 8개 도시, 강수·일사 공란은 0(무강수·야간), 인구 가중 평균(대략 인구, 백만 명)
POP = {'서울': 9.4, '부산': 3.3, '인천': 3.0, '대구': 2.4, '대전': 1.4, '광주': 1.4, '수원': 1.2, '울산': 1.1}
a = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(glob.glob('data/raw/asos/*.csv'))], ignore_index=True)
a['일시'] = pd.to_datetime(a['tm'])
for c in ['ta', 'hm', 'ws', 'rn', 'icsr']:
    a[c] = pd.to_numeric(a[c], errors='coerce')
a[['rn', 'icsr']] = a[['rn', 'icsr']].fillna(0)
say('기상 행 수:', len(a), '| 지점별:', a.groupby('stnNm').size().to_dict())
say('기상 결측(%):', (a[['ta', 'hm', 'ws']].isna().mean() * 100).round(2).to_dict())
a['wt'] = a['stnNm'].map(POP)
wx = {}
for c in ['ta', 'hm', 'ws', 'rn', 'icsr']:
    ok = a[c].notna()
    wx[c] = (a.loc[ok, c] * a.loc[ok, 'wt']).groupby(a.loc[ok, '일시']).sum() / a.loc[ok, 'wt'].groupby(a.loc[ok, '일시']).sum()
W = pd.DataFrame(wx).add_prefix('가중_')
city = a.pivot_table(index='일시', columns='stnNm', values='ta').add_prefix('기온_')   # 도시별 기온(EDA용)

# 3) 통합 (기상 tm은 정시 관측 → 전력 구간 끝 시각과 같은 정시로 맞춤)
m = p.merge(W, left_on='일시', right_index=True, how='left').merge(city, left_on='일시', right_index=True, how='left')
say('통합:', m.shape, '| 기상 없는 시간:', m['가중_ta'].isna().sum())
m.to_csv('data/processed/power_weather_hourly.csv.gz', index=False, compression='gzip')
say('연도별 평균·최대 수요(MWh):')
say(m.groupby(m['날짜'].dt.year)['수요'].agg(['mean', 'max']).round(0).astype(int).to_string())
open('output/01_통합_요약.txt', 'w', encoding='utf-8').write('\n'.join(log))
