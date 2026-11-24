"""기상청 ASOS 시간자료 API로 주요 도시 시간별 기온·습도 등을 받아 CSV로 저장합니다.
사용법 (이 폴더에서):  python 00_기상수집.py 2013 2025
- 인증키는 같은 폴더의 .env 파일(DATA_GO_KR_KEY=...)에서 읽습니다. .env는 .gitignore에 있어 GitHub에 올라가지 않습니다.
- 지점: 서울·인천·수원·대전·대구·광주·부산·울산 (인구 많은 도시 → 전국 수요와 맞추기 위해 나중에 가중평균)
- 한 달씩 요청 (한 번에 최대 1년, 한 페이지 최대 999건 → 한 달 744건이면 1회 호출)
"""
import os, sys, time, calendar
import requests, pandas as pd

def load_key():
    if os.environ.get('DATA_GO_KR_KEY'): return os.environ['DATA_GO_KR_KEY']
    for line in open('.env', encoding='utf-8'):
        if line.startswith('DATA_GO_KR_KEY='): return line.strip().split('=', 1)[1]
    sys.exit('.env에 DATA_GO_KR_KEY가 없습니다.')

KEY = load_key()
URL = 'http://apis.data.go.kr/1360000/AsosHourlyInfoService/getWthrDataList'
STATIONS = {108: '서울', 112: '인천', 119: '수원', 133: '대전', 143: '대구', 156: '광주', 159: '부산', 152: '울산'}
y0, y1 = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (2013, 2025)
os.makedirs('data/raw/asos', exist_ok=True)

for stn, name in STATIONS.items():
    for y in range(y0, y1 + 1):
        out = f'data/raw/asos/asos_{stn}_{name}_{y}.csv'
        if os.path.exists(out):
            print('있음, 건너뜀:', out); continue
        rows = []
        for m in range(1, 13):
            last = calendar.monthrange(y, m)[1]
            p = dict(serviceKey=KEY, numOfRows=999, pageNo=1, dataType='JSON', dataCd='ASOS', dateCd='HR',
                     startDt=f'{y}{m:02d}01', startHh='00', endDt=f'{y}{m:02d}{last}', endHh='23', stnIds=stn)
            for attempt in range(3):
                try:
                    r = requests.get(URL, params=p, timeout=60)
                    body = r.json()['response']
                    if body['header']['resultCode'] != '00':
                        print('오류:', body['header']); break
                    items = body['body']['items']['item']
                    rows += items if isinstance(items, list) else [items]
                    break
                except Exception as e:
                    print(f'재시도 {attempt+1}: {name} {y}-{m:02d}', str(e)[:120], r.text[:200] if 'r' in dir() else '')
                    time.sleep(2)
            time.sleep(0.15)
        df = pd.DataFrame(rows)
        df.to_csv(out, index=False, encoding='utf-8-sig')
        print(f'{name} {y}: {len(df)}행 저장')
print('완료')
