"""② 수요 집계 (demand.py): 연령별 인구 -> 동별 총인구·65세 이상·고령비율·75세 이상 -> 동 좌표 -> 구별 장애인 -> 동별 이동약자.

입력: data/연령별 인구 (청주시 읍면동 2026.10).csv, 행정동 중심좌표 (UTM-K).tsv, 등록장애인 수 (시군구별 2025).csv, 동별인구_청주_43개동.csv
출력: data/정제_동별 인구 (청주 43개 동).csv, data/정제_구별 취약계층 (청주 4개 구).csv"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from config import DATA


def run(shelter):
    # [2A-12] 불러오기 (숫자에 쉼표 -> thousands=',')
    pop = pd.read_csv(os.path.join(DATA, '연령별 인구 (청주시 읍면동 2026.10).csv'), encoding='utf-8-sig', thousands=',')
    print(pop.shape)

    # [2A-13] 이름과 행정동 코드 나누기  예) '충청북도 청주시 상당구 낭성면(4311131000)'
    pop['코드'] = pop['행정구역'].str.split('(').str[1].str.replace(')', '').astype('int64')
    pop['이름'] = pop['행정구역'].str.split('(').str[0].str.strip()

    # [2A-14] 합계 행 분리 (코드 끝 5자리 00000 = 시·구 합계 -> 그대로 두면 인구 중복 합산)
    is_total = pop['코드'] % 100000 == 0
    print('합계 행:', pop.loc[is_total, '이름'].tolist())
    gu_pop = pop[is_total & (pop['코드'] != 4311000000)].copy()
    dong = pop[~is_total].copy()
    print('읍면동:', len(dong))

    # [2A-15] 65세 이상 인구, 고령비율 (5세 단위라 65세부터 정확히 합산)
    old_cols = [c for c in pop.columns if any(a in c for a in ['65~69', '70~74', '75~79', '80~84', '85~89', '90~94', '95~99', '100세'])]

    def add_old(df):
        df['총인구'] = df['2026년10월_계_총인구수']
        df['65세이상'] = df[old_cols].sum(axis=1)
        df['고령비율'] = (df['65세이상'] / df['총인구'] * 100).round(1)
        df['75세이상'] = df[old_cols[2:]].sum(axis=1)   # 걷기 힘든 후기고령 (이동약자 계산용)
        return df

    dong = add_old(dong)
    gu_pop = add_old(gu_pop)
    dong['구'] = dong['이름'].str.split().str[2]
    dong['동'] = dong['이름'].str.split().str[3]

    # [2A-16] 결측치·인구 0 확인
    print('결측치:', dong[['총인구', '65세이상']].isna().sum().sum())
    print('인구 0인 동:', (dong['총인구'] == 0).sum())

    # [2A-17] 동 중심좌표 붙이기 (대피소와 같은 UTM-K 미터 단위)
    cen = pd.read_csv(os.path.join(DATA, '행정동 중심좌표 (UTM-K).tsv'), sep='\t')[['ADMCD', 'X', 'Y']]
    cen.columns = ['코드', 'X', 'Y']
    dong = pd.merge(dong, cen, on='코드', how='left')
    print('좌표 없는 동:', dong['X'].isna().sum())

    # [2A-18] 동 위도·경도 추정: 대피소의 (X, Y) -> (위도, 경도) 관계를 선형회귀로 학습
    model = LinearRegression()
    model.fit(shelter[['X', 'Y']], shelter[['위도', '경도']])

    pred = model.predict(shelter[['X', 'Y']])
    err_lat = (abs(pred[:, 0] - shelter['위도']) * 111000).max()   # 위도 1도 = 약 111km
    err_lon = (abs(pred[:, 1] - shelter['경도']) * 89000).max()    # 청주 위도에서 경도 1도 = 약 89km
    print('최대 오차: 위도 %.1fm, 경도 %.1fm' % (err_lat, err_lon))

    dong[['위도', '경도']] = model.predict(dong[['X', 'Y']])

    # [2A-19] 필요한 열만, 고령비율 높은 동 확인
    dong = dong[['코드', '구', '동', '총인구', '65세이상', '고령비율', '75세이상', 'X', 'Y', '위도', '경도']].reset_index(drop=True)
    dong.sort_values('고령비율', ascending=False).head(5)

    # [2A-20] 등록장애인 (KOSIS, 위 3줄은 설명 줄 / 구 단위까지만 공개)
    dis = pd.read_csv(os.path.join(DATA, '등록장애인 수 (시군구별 2025).csv'), encoding='utf-8-sig', skiprows=3, header=None, names=['시도', '시군구', '장애인수'])
    dis = dis[dis['시군구'].str.contains('청주')].copy()
    dis['구'] = dis['시군구'].str.split().str[1].str.replace('청주시', '')
    dis = dis[['구', '장애인수']]
    print('결측치:', dis.isna().sum().sum())
    dis

    # [2A-21] 구별 인구와 합치기 (KOSIS 코드가 인구 파일 코드와 달라서 구 이름으로 merge)
    gu_pop['구'] = gu_pop['이름'].str.split().str[2]
    gu = pd.merge(gu_pop[['구', '총인구', '65세이상', '고령비율']], dis, on='구')
    gu['장애인비율'] = (gu['장애인수'] / gu['총인구'] * 100).round(1)
    gu

    # [2A-22] 독거노인 (시도 단위만 공개 -> 충북 연도별 추이만 참고, 결과 숫자에는 안 씀)
    path = os.path.join(DATA, '독거노인 수 (시도별 2022-2024).csv')
    if os.path.exists(path):
        alone = pd.read_csv(path, encoding='utf-8-sig')
        alone['합계'] = alone[['65-69세', '70-74세', '75-79세', '80-84세', '85세이상']].sum(axis=1)
        print(alone[alone['시도'].str.contains('Chungbuk')][['연도', '합계']].to_string(index=False))
    else:
        print('독거노인 파일 없음 -> 건너뜀 (참고용이라 결과 숫자에는 영향 없음)')

    # [2A-23] 동별 장애인 추정(구 장애인비율 x 동 인구) + 이동약자
    dong = pd.merge(dong, gu[['구', '장애인비율']], on='구', how='left')
    dong['장애인추정'] = (dong['총인구'] * dong['장애인비율'] / 100).round().astype(int)
    dong['이동약자'] = dong['75세이상'] + dong['장애인추정']
    dong['이동약자비율'] = (dong['이동약자'] / dong['총인구'] * 100).round(1)
    dong = dong.drop(columns='장애인비율')
    print('결측치:', dong[['장애인추정', '이동약자']].isna().sum().sum())
    print('75세 이상', dong['75세이상'].sum(), '/ 장애인(추정)', dong['장애인추정'].sum(), '/ 이동약자', dong['이동약자'].sum())
    dong.sort_values('이동약자비율', ascending=False)[['구', '동', '총인구', '이동약자', '이동약자비율']].head()

    # [2A-24] 저장
    dong.to_csv(os.path.join(DATA, '정제_동별 인구 (청주 43개 동).csv'), index=False, encoding='utf-8-sig')
    gu.to_csv(os.path.join(DATA, '정제_구별 취약계층 (청주 4개 구).csv'), index=False, encoding='utf-8-sig')
    print('정제_동별 인구 (청주 43개 동).csv', dong.shape, '/ 총인구', dong['총인구'].sum())
    print('정제_구별 취약계층 (청주 4개 구).csv', gu.shape)

    # [2A-25] 합계 일치, 누락·미연결 확인
    total_row = pop.loc[pop['코드'] == 4311000000, '2026년10월_계_총인구수'].values[0]
    print('청주시 합계 행', total_row, '/ 43개 동 합', dong['총인구'].sum(), '->', '일치' if total_row == dong['총인구'].sum() else '불일치')
    for g in gu['구']:
        a = dong.loc[dong['구'] == g, '총인구'].sum()
        b = gu.loc[gu['구'] == g, '총인구'].values[0]
        print(g, a, '/', b, '->', '일치' if a == b else '불일치')
    print('좌표 없는 동:', dong['X'].isna().sum(), '/ 4개 구 밖 대피시설:', (~shelter['구'].isin(gu['구'])).sum())
    print('대피시설', len(shelter), '곳 / 서류 정원', shelter['수용인원'].sum(), '명 / 대형시설', shelter['대형시설'].sum(), '곳')
    print('이동약자', dong['이동약자'].sum(), '명 / 단순 수용률 %.0f%%' % (shelter['수용인원'].sum() / dong['총인구'].sum() * 100))

    assert total_row == dong['총인구'].sum() == 861711
    assert len(shelter) == 239 and len(dong) == 43 and dong['이동약자'].sum() == 99348

    dong = pd.read_csv(os.path.join(DATA, '정제_동별 인구 (청주 43개 동).csv'))
    gu = pd.read_csv(os.path.join(DATA, '정제_구별 취약계층 (청주 4개 구).csv'))
    house = pd.read_csv(os.path.join(DATA, '동별인구_청주_43개동.csv'))

    # [2-4] 동별 인구에 세대수 붙이기 (단지 주민 수 계산용)
    dong = pd.merge(dong, house[['코드', '세대수', '0_9세']], on='코드', how='left')
    print('세대수 결측:', dong['세대수'].isna().sum(), '/ 세대수 합', dong['세대수'].sum())
    dong['세대당인구'] = dong['총인구'] / dong['세대수']
    dong['일반'] = dong['총인구'] - dong['이동약자']
    print('이동약자', dong['이동약자'].sum(), '명 = 75세 이상', dong['75세이상'].sum(), '+ 장애인(추정)', dong['장애인추정'].sum())

    return dong, gu
