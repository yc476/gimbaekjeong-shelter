"""① 공급 집계 (supply.py): 민방위 대피시설 CSV -> 결측치·사용중지·중복 정리 -> 이상치(IQR) 표시 -> 대피소 스탯(유형·승강기·개방 책임).

입력: data/민방위 대피시설 (충청북도).csv, 대피소_청주_240곳.csv(국민안전24), 공동주택_매칭_194곳.csv
출력: data/정제_대피시설 (청주 사용중).csv, run()이 돌려주는 shelter 표(239곳)"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from config import DATA, OUT


def run():
    raw = pd.read_csv(os.path.join(DATA, '민방위 대피시설 (충청북도).csv'), encoding='utf-8-sig', low_memory=False)
    print(raw.shape)

    # [2A-2] 결측치 확인 (충청북도 원본 전체)
    na = raw.isna().sum()
    print(na[na > 0])

    # [2A-3] 결측치 처리
    # 좌표 없음 -> 거리 계산 불가, 위치를 지어낼 수 없으므로 행 삭제
    before = len(raw)                       # 지우기 전 행 수를 기억해 둔다 (몇 개 지웠는지 보여 주려고)
    # dropna(subset=[열...]) = 그 열이 비어 있는 행만 삭제한다. 좌표 열 두 개 중 하나라도 비면 지운다
    raw = raw.dropna(subset=['좌표정보X(EPSG5179)', '좌표정보Y(EPSG5179)'])
    print('좌표 결측 행 삭제:', before, '->', len(raw))

    # 해제일자 없음 -> 아직 해제 안 된 시설이라 빈칸이 정상 -> '해제안됨'으로 채움
    # 지정일자 없음 -> 배정에 쓰지 않는 열 -> '미상'으로 채움
    # fillna({열: 값}) = 열마다 다른 값으로 빈칸을 채운다 (행은 지우지 않는다)
    raw = raw.fillna({'해제일자': '해제안됨', '지정일자': '미상'})

    na = raw.isna().sum()                   # 열마다 빈칸 개수를 센다
    print('처리 후 남은 결측치:', na[na > 0].to_dict())

    # [2A-4] 청주시만, 필요한 열만
    shelter = raw[raw['소재지전체주소'].str.contains('청주시')]

    cols = ['시설명', '소재지전체주소', '운영상태', '시설위치(지상/지하)', '시설면적(㎡)', '최대수용인원',
            '좌표정보X(EPSG5179)', '좌표정보Y(EPSG5179)', '위도(EPSG4326)', '경도(EPSG4326)']
    shelter = shelter[cols]
    shelter.columns = ['시설명', '주소', '운영상태', '지상지하', '면적', '수용인원', 'X', 'Y', '위도', '경도']
    print('청주시 대피시설:', len(shelter))

    # [2A-5] 사용중인 시설만 (사용중지·일시중지는 실제 대피 불가)
    print(shelter['운영상태'].value_counts())
    before = len(shelter)
    shelter = shelter[shelter['운영상태'] == '사용중']
    print('사용중만:', before, '->', len(shelter))

    # [2A-6] 중복 제거 (같은 시설 두 번 -> 정원 이중 계산)
    print('중복:', shelter.duplicated(subset=['시설명', '주소']).sum())
    shelter = shelter.drop_duplicates(subset=['시설명', '주소'])

    # [2A-7] 구 이름 뽑기, 지상/지하 확인
    shelter['구'] = shelter['주소'].str.split().str[2]
    print(shelter['구'].value_counts())
    print(shelter['지상지하'].value_counts())

    # [2A-8] 수용인원 기준 확인 + 1인 1.43㎡(정부지원 시설 기준) 참고 열
    same = (shelter['면적'].round() == shelter['수용인원']).mean() * 100
    print('수용인원 = 면적(1인 1㎡) 비율: %.1f%%' % same)
    shelter['수용인원_1.43기준'] = (shelter['면적'] / 1.43).astype(int)

    # [2A-9] 이상치 확인: 통계량 + 상자그래프
    print(shelter['수용인원'].describe())   # 개수·평균·최솟값·사분위수·최댓값을 한 번에 보여 준다
    plt.boxplot(shelter['수용인원'])         # 상자 밖의 점 = 다른 값들에서 많이 떨어진 값(이상치 후보)
    plt.title('청주 대피시설 수용인원')
    plt.ylabel('명')
    plt.close()
    # [2A-10] 이상치 확인: IQR
    q1 = shelter['수용인원'].quantile(0.25)   # 작은 쪽에서 25% 지점의 값
    q3 = shelter['수용인원'].quantile(0.75)   # 작은 쪽에서 75% 지점의 값
    iqr = q3 - q1                             # 가운데 50%가 퍼진 폭
    upper = q3 + 1.5 * iqr                    # 이 값을 넘으면 '튀는 값' (통계에서 쓰는 관례 기준)
    lower = q1 - 1.5 * iqr                    # 이 값보다 작아도 튀는 값
    print('IQR:', iqr, '/ 상한:', upper, '/ 하한:', lower)
    print('상한 초과:', (shelter['수용인원'] > upper).sum(), '/ 하한 미만:', (shelter['수용인원'] < lower).sum())

    # 처리: 삭제하지 않고 표시만 (실제 대형 지하주차장 등 = 자연 이상치, 지우면 수용능력 왜곡)
    shelter['대형시설'] = shelter['수용인원'] > upper      # True/False 열을 새로 만든다 (행은 지우지 않는다)
    shelter[shelter['대형시설']].sort_values('수용인원', ascending=False)[['시설명', '구', '수용인원']].head(5)

    # [2A-11] 저장
    shelter = shelter.reset_index(drop=True)
    shelter.to_csv(os.path.join(DATA, '정제_대피시설 (청주 사용중).csv'), index=False, encoding='utf-8-sig')
    print('정제_대피시설 (청주 사용중).csv', shelter.shape, '/ 총 수용인원', shelter['수용인원'].sum())

    shelter = pd.read_csv(os.path.join(DATA, '정제_대피시설 (청주 사용중).csv'))
    safe24 = pd.read_csv(os.path.join(DATA, '대피소_청주_240곳.csv'))
    apt = pd.read_csv(os.path.join(DATA, '공동주택_매칭_194곳.csv'))
    print('대피소(행안부)', shelter.shape, '/ 대피소(국민안전24)', safe24.shape, '/ 공동주택', apt.shape)

    # [2-2] 행안부 239곳 <- 국민안전24 정보 붙이기 (시설명 + 수용인원 기준)
    cols24 = ['id', '시설명', '수용인원', '동', '도로명', '용도', '지정연도', '사고300', '보행사고300', '화학1km']
    shelter = pd.merge(shelter, safe24[cols24], on=['시설명', '수용인원'], how='left')

    print('짝을 못 찾은 대피소:', shelter['id'].isna().sum(), '곳')
    print('두 번 붙은 대피소:', shelter.duplicated(['시설명', '주소']).sum(), '곳')
    only24 = safe24[~safe24['id'].isin(shelter['id'])]
    print('국민안전24에만 있는 곳:', list(only24['시설명']), '-> 행안부 사용중 목록에 없어서 제외')

    # [2-3] 공동주택 정보 붙이기 + 결측치 확인
    shelter = pd.merge(shelter, apt, on='id', how='left')
    print('결측치 개수 (붙인 뒤)')
    print(shelter[['세대수', '준공', 'EV', '관리구분']].isna().sum())

    shelter['EV'] = shelter['EV'].fillna('미확인')
    print()
    print('승강기:', shelter['EV'].value_counts().to_dict())

    # [2-5] 유형 나누기
    APT_WORDS = ['아파트', '단지', '자이', '푸르지오', '힐데스하임', '캐슬', '편한세상', '칸타빌', '비발디', '리슈빌',
                 '베르디움', '하늘채', '아이파크', '우미린', '휴먼시아', '로제비앙', '미래도', '아너스빌', '미소지움',
                 '하트리움', '트릴로채', '뜨란채', '프레지던트', '퀸덤', '한내들', '에버빌', '사랑으로', '휴튼', '지웰',
                 '위브', '나날', '맨션', '빌라', '센트로파크', '하우스토리', '더휴', '브리제하임', '해가든', '그린타운',
                 'S클래스', '테라스', '파밀리에', 'SK뷰', '아침뷰', '리치먼드', '하이젠', '포커스', '베리굿', '우양센트럴',
                 '미소랑', '형석타운', '하이츠']
    PUBLIC_WORDS = ['구청', '주민센터', '행정복지센터', '읍사무소', '청사', '도청', '경찰청', '전시관', '전수관',
                    '예술의전당', '대학교']

    def has_word(name, words):
        for w in words:
            if w in name:
                return True
        return False

    def classify(name, use):
        if '지하도' in name or '지하보도' in name:
            return '지하도'
        if '롯데시네마' in name or '롯데마트' in name or '매장' in name:
            return '상업매장'
        if '401동 지하 1층' in name:
            return '주거실내'
        if has_word(name, PUBLIC_WORDS) or use == '관공서':
            if '주차장' in name:
                return '공공주차장'
            return '공공실내'
        if has_word(name, APT_WORDS) or use == '주거시설':
            return '주거주차장'
        if '주차장' not in name and use != '주차장':
            return '업무실내'
        return '업무상업주차장'

    shelter['유형'] = [classify(n, u) for n, u in zip(shelter['시설명'], shelter['용도'])]
    print(shelter['유형'].value_counts())

    # [2-6] 도로 등급, 개방 책임, 지하 깊이
    def road_grade(road):
        if road.endswith('길'):
            return '길'
        if road.endswith('대로') and road != '짐대로':
            return '대로'
        return '로'

    def opener(row):
        t = row['유형']
        if t == '지하도':
            return '상시개방'
        if t == '공공실내' or t == '공공주차장':
            return '당직있음'
        if t == '상업매장':
            return '영업외폐쇄'
        if t == '주거주차장' or t == '주거실내':
            if pd.isna(row['세대수']):
                return '미확인'
            if row['관리구분'] == '의무관리' or pd.notna(row['관리방식']):
                return '관리사무소'
            return '관리주체없음'
        return '건물관리실'

    def depth(name):
        for k in [3, 2]:
            if str(k) + '층' in name:
                return k
        return 1

    shelter['도로등급'] = shelter['도로명'].apply(road_grade)
    shelter['개방책임'] = shelter.apply(opener, axis=1)
    shelter['지하깊이'] = shelter['시설명'].apply(depth)
    print('도로 등급:', shelter['도로등급'].value_counts().to_dict())
    print('개방 책임:', shelter['개방책임'].value_counts().to_dict())
    print('대형시설(IQR 이상치, 2-A 표시):', shelter['대형시설'].sum(), '곳')

    return shelter
