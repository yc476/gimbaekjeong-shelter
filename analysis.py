"""③ 분석 (analysis.py): 실효 정원 -> 출발점 -> 배정(기존 vs 김백정) -> 단계별·민감도·한계 시험 -> 스탯카드 -> 동별 취약도 순위 -> 결과 저장·검증.

계산식 ①실효 정원 ②배정 ③현장 확인 가점. 숫자는 모두 여기서 나온다."""
import os
import numpy as np
import pandas as pd
from datetime import date
from config import DATA, OUT


def run(shelter, dong, gu):
    # [2-7] 아파트 단지 묶기: 같은 단지에 대피소가 여러 곳이면 세대수를 면적 비율로 나눔
    def dong_key(x):
        return str(x).replace('.', '').replace('제', '')

    dong['동키'] = dong['동'].apply(dong_key)
    shelter['동코드'] = shelter['동'].apply(dong_key).map(dict(zip(dong['동키'], dong['코드'])))
    print('동을 못 찾은 대피소:', shelter['동코드'].isna().sum())

    shelter['단지키'] = np.where(shelter['세대수'].notna(), shelter['단지명'].astype(str) + '|' + shelter['동코드'].astype(str), None)
    area_sum = shelter.groupby('단지키')['면적'].transform('sum')
    shelter['세대수_배분'] = shelter['세대수'] * shelter['면적'] / area_sum
    print('공동주택을 맞춘 대피소', shelter['세대수'].notna().sum(), '곳 / 단지', shelter['단지키'].nunique(), '개')

    # [3-0] 가정값
    SPEED = {'일반': 1.0, '이동약자': 0.8}  # m/s, 이동약자 0.8 = 경찰청 교통약자 보행신호 기준 (2022년부터 0.7, 3-7에서 비교)
    MIN_LIMIT = 15                         # 대피 목표 시간(분), 우리 가정
    CAR_PER_HH = 402466 / 416413           # 세대당 자가용 승용차 = 충북 자동차 등록현황(2026.9) ÷ 청주 세대수(2026.10)
    M2_PER_CAR = 35                        # 통로 포함 차 1대당 지하주차장 면적 (강지연 외 2017: 35.1~36.3㎡)
    SLOT_OLD = 11.5                        # 주차구획 2.3×5.0m (주차장법 시행규칙, 2019.3 이전)
    SLOT_NEW = 12.5                        # 2.5×5.0m (2019.3 이후 -> 2022년 이후 준공 단지에 적용)
    HOME = {'새벽': 0.90, '낮': 0.45}       # 아파트 주차장에 차가 서 있는 비율 (가정)
    OCC_OTHER = {'업무상업주차장': {'새벽': 0.20, '낮': 0.80}, '공공주차장': {'새벽': 0.15, '낮': 0.75}}  # (가정)
    FIXED = {'상업매장': 0.30, '공공실내': 0.15, '주거실내': 0.15, '업무실내': 0.15}   # 진열대·집기 (가정)
    FLOOR = 0.30                           # 아무리 깎여도 서류 정원의 30%는 남김
    FILL_FIRST = 0.80                      # 김백정: 모든 대피소를 80%까지 먼저 채움
    NO_EV_PENALTY = 300                    # 승강기 없는 대피소에 약자를 보낼 때 300m 벌점 (가정)
    # 5단계: 대피소 안 약자 조건 (현장을 다 가 볼 수 없어서 기록된 자료로 계산)
    OLD_AREA = 1.43                        # 이동약자 1인 면적(㎡) = 정부지원 대피시설 기준 (문화일보). 서류 정원은 1인 1㎡라 약자 1명 = 1.43명분 자리
    UNKNOWN_EV_PENALTY = 150               # 승강기 여부를 모르는 곳: 없음의 절반 (가정). 상가 지하 대피소는 승강기 없이 계단뿐인 곳이 있음 (경인일보 2024)
    # 계산에서 뺀 것 (영향이 작거나 근거가 약함): 출입구 병목, 외부 유입, 새벽 개방, 주변 위험 거리 가중 -> 스탯카드·현장 확인에만 남김
    APT_WALK = 150                         # 단지 안에서 주차장 입구까지 최소 거리(m)

    # [3-1] 실효 정원 계산 함수
    def car_occupancy(row, time, k):
        # 한 대피소의 '주차장이 얼마나 찼나' (0 = 텅 빔, 1 = 꽉 참)를 돌려준다
        # time = '새벽'/'낮', k = 민감도(-1 낙관, 0 기본, +1 비관)
        t = row['유형']
        if t == '주거주차장':
            if pd.isna(row['세대수_배분']):
                return np.nan                      # 결측 -> 아래에서 같은 유형 중앙값
            cars = row['세대수_배분'] * CAR_PER_HH * min(1.0, HOME[time] + 0.1 * k)   # 서 있는 차 = 세대수 x 세대당 차량 x 집에 있는 비율(재차율)
            spaces = row['면적'] / M2_PER_CAR                                          # 주차면 수 = 면적 / 차 한 대 면적(35㎡)
            return min(1.0, cars / spaces)                                             # 차 / 주차면, 단 1을 넘기지 않는다(넘치면 꽉 찬 것)
        if t in OCC_OTHER:
            return min(1.0, max(0.0, OCC_OTHER[t][time] + 0.1 * k))
        return 0.0

    def effective_capacity(time='새벽', layers=('차량', '집기'), k=0):
        occ = shelter.apply(lambda r: car_occupancy(r, time, k), axis=1)   # 대피소 한 줄(r)마다 위 함수를 적용한다
        occ = occ.fillna(occ[shelter['유형'] == '주거주차장'].median())     # 결측치 처리: 중앙값
        slot = np.where(shelter['준공'] >= 2022, SLOT_NEW, SLOT_OLD) / M2_PER_CAR   # 준공 연도에 따라 법정 주차 면적을 골라 '차 한 대가 막는 비율'로 바꾼다
        ded = pd.DataFrame(0.0, index=shelter.index, columns=['차량', '집기'])
        if '차량' in layers:
            ded['차량'] = slot * occ                  # 차량 감점 = 차 한 대가 막는 비율 x 주차장이 찬 정도
        if '집기' in layers:
            ded['집기'] = shelter['유형'].map(FIXED).fillna(0) + 0.1 * k * shelter['유형'].isin(FIXED)
        coef = np.maximum(FLOOR, 1 - ded.sum(axis=1))   # 남는 비율 = 1 - (차량 + 집기), 아무리 깎여도 FLOOR(30%)는 남긴다
        cap = shelter['수용인원'] * coef                # 실효 정원 = 서류 정원 x 남는 비율
        return cap.values, occ, ded

    cap_night, occ_night, ded_night = effective_capacity('새벽')
    cap_day, occ_day, _ = effective_capacity('낮')
    shelter['실효_새벽'] = cap_night
    shelter['실효_낮'] = cap_day
    shelter['실효비율'] = shelter['실효_새벽'] / shelter['수용인원']
    shelter['차량점유_새벽'] = occ_night
    for c in ['차량', '집기']:
        shelter['감점_' + c] = ded_night[c]

    paper = shelter['수용인원'].sum()
    print('서류 정원 %d명 -> 실효(새벽) %d명 (%.0f%%) / 실효(낮) %d명' % (paper, cap_night.sum(), cap_night.sum() / paper * 100, cap_day.sum()))
    print('청주 인구 대비 수용률: 서류 %.0f%% -> 새벽 %.0f%%' % (paper / dong['총인구'].sum() * 100, cap_night.sum() / dong['총인구'].sum() * 100))
    lost = paper - cap_night.sum()
    print('줄어든 자리 중 차량 때문: %.0f%%' % ((shelter['수용인원'] * ded_night['차량']).sum() / (shelter['수용인원'] * ded_night.sum(axis=1)).sum() * 100))

    # [3-2] 위험점수
    def points(value, cuts):
        p = 0
        for c in cuts:
            if value >= c:
                p = p + 1
        return p

    shelter['위험점수'] = (shelter['보행사고300'].apply(lambda v: points(v, [1, 5, 10]))
                        + shelter['사고300'].apply(lambda v: points(v, [10, 30, 50]))
                        + shelter['화학1km'].apply(lambda v: points(v, [1, 3, 10])))
    shelter['위험등급'] = pd.cut(shelter['위험점수'], [-1, 2, 5, 9], labels=['낮음', '보통', '높음']).astype(str)
    print(shelter['위험등급'].value_counts().to_dict())

    # [3-3] 출발점 만들기
    def make_origins(mode):
        if mode == '동중심':
            o = dong[['코드', 'X', 'Y', '이동약자', '일반']].copy()
            o['종류'] = '동중심'
            return o
        a = shelter[shelter['단지키'].notna()].copy()
        a['X면적'] = a['X'] * a['면적']
        a['Y면적'] = a['Y'] * a['면적']
        cpx = a.groupby('단지키').agg(코드=('동코드', 'first'), 세대수=('세대수', 'first'),
                                    X면적=('X면적', 'sum'), Y면적=('Y면적', 'sum'), 면적=('면적', 'sum')).reset_index()
        cpx['X'] = cpx['X면적'] / cpx['면적']
        cpx['Y'] = cpx['Y면적'] / cpx['면적']
        cpx = pd.merge(cpx, dong[['코드', '세대당인구', '총인구', '이동약자']], on='코드', how='left')
        cpx['인구'] = cpx['세대수'] * cpx['세대당인구']
        tot = cpx.groupby('코드')['인구'].transform('sum')
        limit = cpx['총인구'] * 0.95
        cpx['인구'] = np.where(tot > limit, cpx['인구'] * limit / tot, cpx['인구'])
        cpx['이동약자'] = cpx['인구'] * cpx['이동약자'] / cpx['총인구']
        cpx['일반'] = cpx['인구'] - cpx['이동약자']
        cpx['종류'] = '아파트단지'
        rest = dong[['코드', 'X', 'Y', '이동약자', '일반']].astype({'이동약자': float, '일반': float}).set_index('코드')
        used = cpx.groupby('코드')[['이동약자', '일반']].sum()
        rest.loc[used.index, '이동약자'] = rest.loc[used.index, '이동약자'] - used['이동약자']
        rest.loc[used.index, '일반'] = rest.loc[used.index, '일반'] - used['일반']
        rest = rest.reset_index()
        rest['종류'] = '동중심(나머지)'
        return pd.concat([cpx[['코드', 'X', 'Y', '이동약자', '일반', '종류']], rest], ignore_index=True)

    def distance_table(o):
        D = np.sqrt((o['X'].values[:, None] - shelter['X'].values[None, :]) ** 2
                    + (o['Y'].values[:, None] - shelter['Y'].values[None, :]) ** 2)
        is_apt = (o['종류'] == '아파트단지').values
        return np.where(is_apt[:, None], np.maximum(D, APT_WALK), D)

    o_apt = make_origins('단지')
    print('출발점: 동 중심 43곳 -> 단지 보정', len(o_apt), '곳 / 인구 합', round(o_apt['이동약자'].sum() + o_apt['일반'].sum()))

    # [3-4] 배정 함수
    def assign_final(o, D, cap):
        left = cap.astype(float).copy()
        a_old = np.zeros(D.shape)
        a_adult = np.zeros(D.shape)
        jobs = [('이동약자', '이동약자비율', a_old), ('일반', '고령비율', a_adult)]
        for who, key, alloc in jobs:
            for code_ in dong.sort_values(key, ascending=False)['코드']:
                for i in o.index[o['코드'] == code_]:
                    rem = o.loc[i, who]
                    for j in np.argsort(D[i]):
                        if rem <= 1e-9:
                            break
                        t = min(rem, left[j])
                        if t > 0:
                            alloc[i, j] = alloc[i, j] + t
                            left[j] = left[j] - t
                            rem = rem - t
        return a_old, a_adult

    def fill(demand, cap, cost, size=1.0):
        # demand = 출발점마다 대피할 사람 수, cap = 대피소마다 남은 자리, cost = (출발점 x 대피소) 점수표
        # size: 한 사람이 차지하는 자리 (일반 1, 5단계 약자 1.43)
        # 하는 일: 점수가 낮은(= 가깝고 좋은) 짝부터, 사람이 남아 있고 자리가 남아 있으면 채워 넣는다
        n_sh = cost.shape[1]                 # 대피소 개수
        alloc = np.zeros(cost.shape)         # 결과표: alloc[i, j] = 출발점 i에서 대피소 j로 보낸 사람 수
        left = demand.astype(float).copy()   # 아직 못 보낸 사람 수 (원본은 건드리지 않으려고 복사)
        remaining = left.sum()               # 전체 남은 사람 수
        # argsort(cost, axis=None) = 표 전체를 점수 낮은 순으로 줄 세운 번호. 번호 k -> (줄 i, 열 j)로 되돌려 쓴다
        for k in np.argsort(cost, axis=None, kind='stable'):     # 점수 작은 짝부터
            if remaining <= 0.5:
                break
            i = k // n_sh                    # 몫 = 출발점 번호
            j = k % n_sh                     # 나머지 = 대피소 번호
            if left[i] <= 0 or cap[j] <= 1e-9:
                continue                     # 보낼 사람이 없거나 자리가 없으면 다음 짝으로
            t = min(left[i], cap[j] / size)  # 보낼 수 있는 수 = 남은 사람과 (남은 자리 / 1인 자리) 중 작은 쪽
            alloc[i, j] = alloc[i, j] + t
            left[i] = left[i] - t
            cap[j] = cap[j] - t * size
            remaining = remaining - t
        return alloc, left

    no_ev = (shelter['EV'] == '부').values
    unknown_ev = (shelter['EV'] == '미확인').values

    def weak_penalty(weak_rules):
        # 약자를 그 대피소로 보낼 때 더하는 거리 벌점(m)
        pen = NO_EV_PENALTY * no_ev
        if weak_rules:
            pen = pen + UNKNOWN_EV_PENALTY * unknown_ev
        return pen

    def assign_improved(o, D, cap, weak_rules=False):
        old = o['이동약자'].values
        adult = o['일반'].values
        size = OLD_AREA if weak_rules else 1.0
        cost_old = D + weak_penalty(weak_rules)[None, :]   # 약자 점수 = 거리 + 승강기 벌점 ([None, :]은 벌점을 모든 출발점 줄에 똑같이 더하는 모양 맞추기)
        cost_adult = D                                     # 일반 주민 점수 = 거리 그대로
        room = cap * FILL_FIRST                            # 1차로는 정원의 80%까지만 채운다
        a_old, left_old = fill(old, room, cost_old, size)       # 1차: 약자를 먼저
        a_adult, left_adult = fill(adult, room, cost_adult)     # 1차: 그다음 일반 주민
        room = room + cap * (1 - FILL_FIRST)               # 2차: 남은 20%를 열어 준다 (1차에서 쓴 만큼은 이미 빠져 있다)
        b_old, left_old = fill(left_old, room, cost_old, size)
        b_adult, left_adult = fill(left_adult, room, cost_adult)
        return a_old + b_old, a_adult + b_adult

    def walk_minutes(D, who):
        return np.round(np.round(D) / SPEED[who] / 60)

    def summarize(o, D, cap, a_old, a_adult, size=1.0):
        old = o['이동약자'].values
        adult = o['일반'].values
        total = old.sum() + adult.sum()
        near = D.argmin(axis=1)
        load0 = np.bincount(near, weights=old + adult, minlength=len(shelter))
        over0 = np.maximum(0, load0 - cap)
        load = a_old.sum(axis=0) + a_adult.sum(axis=0)
        space = a_old.sum(axis=0) * size + a_adult.sum(axis=0)     # 차지한 자리 (5단계는 약자 1.43명분)
        far_old = a_old * (walk_minutes(D, '이동약자') > MIN_LIMIT)
        far_codes = o['코드'].values[far_old.sum(axis=1) > 0.5]
        r = {}
        r['정원 합'] = cap.sum()
        r['기존_못 들어감'] = over0.sum()
        r['기존_넘친 대피소'] = int((over0 > 0.5).sum())
        r['기존_사람 가는 대피소'] = int((load0 > 0.5).sum())
        r['기존_평균거리(m)'] = (D[np.arange(len(o)), near] * (old + adult)).sum() / total
        r['김백정_못 들어감'] = max(0.0, total - load.sum())
        r['김백정_넘친 대피소'] = int((space > cap + 0.5).sum())
        r['김백정_사람 가는 대피소'] = int((load > 0.5).sum())
        r['김백정_평균거리(m)'] = ((a_old + a_adult) * D).sum() / load.sum()
        r['김백정_80% 넘는 대피소'] = int((space > cap * 0.8 + 0.5).sum())
        r['김백정_만석 대피소'] = int(((space >= cap * 0.999) & (cap > 0.5)).sum())
        r['기존_약자 15분 안(%)'] = (old * (walk_minutes(D[np.arange(len(o)), near], '이동약자') <= MIN_LIMIT)).sum() / old.sum() * 100
        r['일반_15분 안(%)'] = (a_adult * (walk_minutes(D, '일반') <= MIN_LIMIT)).sum() / a_adult.sum() * 100
        r['약자_15분 안(%)'] = (a_old * (walk_minutes(D, '이동약자') <= MIN_LIMIT)).sum() / a_old.sum() * 100
        r['이송지원_인원'] = far_old.sum()
        r['이송지원_동수'] = len(set(far_codes))
        r['도보권 밖 약자(가장 가까운 곳도 15분 밖)'] = old[walk_minutes(D.min(axis=1), '이동약자') > MIN_LIMIT].sum()
        r['승강기없는곳 약자_기존'] = (old * no_ev[near]).sum()
        r['승강기없는곳 약자_김백정'] = (a_old * no_ev[None, :]).sum()
        r['승강기모름 약자_기존'] = (old * unknown_ev[near]).sum()
        r['승강기모름 약자_김백정'] = (a_old * unknown_ev[None, :]).sum()
        r['약자 자리(1.43㎡)'] = (a_old.sum() * size) if size > 1 else 0.0
        return r, load0, load

    def run(cap, mode, rule):
        o = make_origins(mode)
        D = distance_table(o)
        size = 1.0
        if rule == '최종본':
            a_old, a_adult = assign_final(o, D, cap)
        elif rule == '개선':
            a_old, a_adult = assign_improved(o, D, cap)
        else:                                   # '개선+약자' (5단계)
            a_old, a_adult = assign_improved(o, D, cap, weak_rules=True)
            size = OLD_AREA
        r, load0, load = summarize(o, D, cap, a_old, a_adult, size)
        detail = {'o': o, 'D': D, 'a_old': a_old, 'a_adult': a_adult, 'load0': load0, 'load': load, 'cap': cap, 'size': size}
        return r, detail
    print('함수 준비 완료')

    # [3-5] 0~5단계
    ALL = ('차량', '집기')
    steps = [
        ('0 최종본 (서류 정원)', (), '동중심', '최종본'),
        ('1 + 차량 점유', ('차량',), '동중심', '최종본'),
        ('2 + 집기', ALL, '동중심', '최종본'),
        ('3 + 출발점 보정 (단지 주민은 단지에서)', ALL, '단지', '최종본'),
        ('4 + 배정 개선 (점수순·승강기 없음·80% 분산)', ALL, '단지', '개선'),
        ('5 + 대피소 안 약자 조건 (1인 1.43㎡·승강기 모름)', ALL, '단지', '개선+약자'),
    ]
    rows = []
    keep = {}
    for name, layers, mode, rule in steps:
        if len(layers) == 0:
            cap = shelter['수용인원'].values.astype(float)
        else:
            cap = effective_capacity('새벽', layers)[0]
        r, det = run(cap, mode, rule)
        r['단계'] = name
        rows.append(r)
        keep[name] = det

    r143, _ = run(shelter['수용인원_1.43기준'].values.astype(float), '동중심', '최종본')
    r143['단계'] = '참고: 최종본 + 정원 1인 1.43㎡'
    rows.append(r143)

    stage_table = pd.DataFrame(rows).set_index('단계')
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    show = ['정원 합', '기존_못 들어감', '기존_넘친 대피소', '김백정_못 들어감', '김백정_평균거리(m)', '김백정_80% 넘는 대피소',
            '이송지원_인원', '이송지원_동수', '승강기없는곳 약자_김백정', '승강기모름 약자_김백정']
    print(stage_table[show].round(1).to_string())

    # [3-5-1] 0단계 = 11/23 최종본인지 확인 (다르면 여기서 멈춤)
    s0 = stage_table.iloc[0]
    assert round(s0['기존_못 들어감']) == 502601
    assert s0['기존_넘친 대피소'] == 32 and s0['기존_사람 가는 대피소'] == 38
    assert round(s0['기존_평균거리(m)'], 1) == 1074.5
    assert round(s0['김백정_못 들어감']) == 0 and s0['김백정_넘친 대피소'] == 0
    assert round(s0['김백정_평균거리(m)'], 1) == 1286.9 and s0['김백정_사람 가는 대피소'] == 136
    assert round(s0['이송지원_인원']) == 39431 and s0['이송지원_동수'] == 18
    s143 = stage_table.loc['참고: 최종본 + 정원 1인 1.43㎡']
    assert round(s143['김백정_못 들어감']) == 0 and round(s143['김백정_평균거리(m)'], 1) == 1396.5
    print('0단계 = 11/23 최종본 숫자와 전부 일치')

    # [3-6] 최종 비교표
    FINAL = steps[-1][0]
    det = keep[FINAL]
    fin = stage_table.loc[FINAL]
    compare = pd.DataFrame({
        '기존 방식': [fin['기존_못 들어감'], fin['기존_넘친 대피소'], fin['기존_사람 가는 대피소'], fin['기존_평균거리(m)'],
                   fin['승강기없는곳 약자_기존'], fin['승강기모름 약자_기존']],
        '김백정': [fin['김백정_못 들어감'], fin['김백정_넘친 대피소'], fin['김백정_사람 가는 대피소'], fin['김백정_평균거리(m)'],
                fin['승강기없는곳 약자_김백정'], fin['승강기모름 약자_김백정']],
    }, index=['못 들어가는 사람(명)', '정원 넘친 대피소(곳)', '사람이 가는 대피소(곳)', '평균 이동거리(m)', '승강기 없는 곳에 간 약자(명)',
              '승강기 여부 모르는 곳에 간 약자(명)']).round()
    print(compare.astype(int).to_string())
    print()
    print('일반 주민 15분 안 도착 %.1f%% / 이동약자 15분 안 도착 %.1f%%' % (fin['일반_15분 안(%)'], fin['약자_15분 안(%)']))
    print('이송 지원 대상(배정 대피소까지 걸어서 15분 넘는 이동약자) %d명, %d개 동' % (fin['이송지원_인원'], fin['이송지원_동수']))

    # A-② 주변 인구와 비교: 기존 방식이면 정원의 몇 배가 몰리나
    shelter['기존_몰림'] = det['load0']
    shelter['몰림배율'] = det['load0'] / np.maximum(det['cap'], 1)
    top = shelter.sort_values('몰림배율', ascending=False)[['구', '시설명', '수용인원', '실효_새벽', '기존_몰림', '몰림배율']].head(5)
    print()
    print('기존 방식에서 가장 많이 몰리는 대피소 (실효 정원 대비)')
    print(top.round(1).to_string(index=False))

    # A-③ 꽉 차면 다른 곳 안내: 가장 가까운 곳이 아닌 대피소로 미리 안내받는 인원
    o = det['o']
    D = det['D']
    near = D.argmin(axis=1)
    assigned = det['a_old'] + det['a_adult']
    moved = assigned.sum() - assigned[np.arange(len(o)), near].sum()
    print()
    print('가장 가까운 곳이 아닌 대피소로 미리 안내: %d명 (%.0f%%)' % (moved, moved / assigned.sum() * 100))

    # [3-7] 민감도
    sens_rows = []
    for case, k in [('낙관', -1), ('기본', 0), ('비관', 1)]:
        r, _ = run(effective_capacity('새벽', ALL, k)[0], '단지', '개선+약자')
        r['경우'] = case
        sens_rows.append(r)
    SPEED['이동약자'] = 0.7
    r, _ = run(effective_capacity('새벽', ALL, 0)[0], '단지', '개선+약자')
    r['경우'] = '기본 + 약자 0.7 m/s'
    sens_rows.append(r)
    SPEED['이동약자'] = 0.8
    r, _ = run(cap_day, '단지', '개선+약자')
    r['경우'] = '낮 기본 (참고)'
    sens_rows.append(r)
    sens = pd.DataFrame(sens_rows).set_index('경우')
    print(sens[['정원 합', '기존_못 들어감', '기존_넘친 대피소', '김백정_못 들어감', '김백정_평균거리(m)', '약자_15분 안(%)', '이송지원_인원']].round(1).to_string())
    print()
    print('어느 경우든 김백정 못 들어감 0명:', (sens['김백정_못 들어감'].round() == 0).all())

    # [3-7-1] 참여율 민감도
    cap_dawn = effective_capacity('새벽', ALL, 0)[0]
    part_rows = []
    for p in [1.0, 0.7, 0.5, 0.3, 0.2, 0.1]:
        o = make_origins('단지').copy()
        o['이동약자'] = o['이동약자'] * p
        o['일반'] = o['일반'] * p
        D = distance_table(o)
        a_old, a_adult = assign_improved(o, D, cap_dawn.copy(), weak_rules=True)
        r, _, _ = summarize(o, D, cap_dawn, a_old, a_adult, OLD_AREA)
        part_rows.append({'참여율(%)': int(round(p * 100)),
                          '기존_못 들어감': r['기존_못 들어감'], '기존_넘친 대피소': r['기존_넘친 대피소'],
                          '김백정_못 들어감': r['김백정_못 들어감'], '김백정_평균거리(m)': r['김백정_평균거리(m)'],
                          '승강기 없거나 모르는 곳 약자_기존': r['승강기없는곳 약자_기존'] + r['승강기모름 약자_기존'],
                          '승강기 없거나 모르는 곳 약자_김백정': r['승강기없는곳 약자_김백정'] + r['승강기모름 약자_김백정'],
                          '이송지원_인원': r['이송지원_인원']})
    part = pd.DataFrame(part_rows).set_index('참여율(%)')
    print(part.round(0).astype(int).to_string())
    assert round(part.loc[100, '기존_못 들어감']) == round(fin['기존_못 들어감'])        # 100%는 3-6과 같아야 한다
    print()
    print('어느 참여율에서든 김백정 못 들어감 0명:', (part['김백정_못 들어감'].round() == 0).all())
    print('참여율 10%%에서도 기존 방식은 %d곳이 정원을 넘긴다' % part.loc[10, '기존_넘친 대피소'])

    # [3-7-2] 배정 준수율 민감도
    o_c = make_origins('단지')
    D_c = distance_table(o_c)
    near_c = D_c.argmin(axis=1)
    bad_ev = no_ev | unknown_ev
    tot_c = (o_c['이동약자'] + o_c['일반']).sum()

    def mixed(q_weak, q_adult, plan_aware=True):
        of = o_c.copy()
        of['이동약자'] = o_c['이동약자'] * q_weak
        of['일반'] = o_c['일반'] * q_adult
        nf_old = (o_c['이동약자'] * (1 - q_weak)).values
        nf_adult = (o_c['일반'] * (1 - q_adult)).values
        load_nf = np.bincount(near_c, weights=nf_old + nf_adult, minlength=len(cap_dawn))
        if plan_aware:                                   # 몰릴 자리를 먼저 비워 두고 배정
            over = np.maximum(0, load_nf - cap_dawn)
            a_old, a_adult = assign_improved(of, D_c, np.maximum(0, cap_dawn - load_nf), weak_rules=True)
        else:                                            # 배정표만 짜고, 나머지는 남은 자리로
            a_old, a_adult = assign_improved(of, D_c, cap_dawn.copy(), weak_rules=True)
            space = a_old.sum(axis=0) * OLD_AREA + a_adult.sum(axis=0)
            over = np.maximum(0, load_nf - np.maximum(0, cap_dawn - space))
        seated = a_old.sum() + a_adult.sum()
        unseated = max(0.0, of[['이동약자', '일반']].sum().sum() - seated)
        weak_bad = (a_old.sum(axis=0) * bad_ev).sum() + (nf_old * bad_ev[near_c]).sum()
        return over.sum() + unseated, int((over > 0.5).sum()), weak_bad

    comp_rows = []
    for q in [1.0, 0.8, 0.6, 0.4, 0.2, 0.0]:
        a_n, a_s, a_w = mixed(q, q, True)
        b_n, b_s, b_w = mixed(q, q, False)
        c_n, c_s, c_w = mixed(1.0, q, True)
        comp_rows.append({'따르는 비율(%)': int(round(q * 100)),
                          '자리 반영_못 들어감': a_n, '자리 반영_넘친 대피소': a_s,
                          '그냥 배정_못 들어감': b_n,
                          '약자만 100% 안내_못 들어감': c_n,
                          '승강기 없거나 모르는 곳 약자_모두 q': a_w,
                          '승강기 없거나 모르는 곳 약자_약자만 100%': c_w})
    comp = pd.DataFrame(comp_rows).set_index('따르는 비율(%)')
    print(comp.round(0).astype(int).to_string())
    assert round(comp.loc[0, '자리 반영_못 들어감']) == round(fin['기존_못 들어감'])          # 아무도 안 따르면 기존 방식과 같다
    assert round(comp.loc[100, '자리 반영_못 들어감']) == 0
    print()
    print('따르는 비율이 80%%여도 못 들어가는 사람이 %d명 생기고(기존 방식의 %d%%), 비율이 낮을수록 기존 방식에 가까워진다' % (comp.loc[80, '자리 반영_못 들어감'], round(comp.loc[80, '자리 반영_못 들어감'] / comp.loc[0, '자리 반영_못 들어감'] * 100)))
    print('일반 주민이 아무도 안 따라도 약자만 안내하면, 승강기 없거나 모르는 곳으로 가는 약자는 %d명에서 %d명으로 줄어든다' % (round(comp.loc[0, '승강기 없거나 모르는 곳 약자_모두 q']), round(comp.loc[0, '승강기 없거나 모르는 곳 약자_약자만 100%'])))

    # [3-7-3] 한계 시험
    cap_base = effective_capacity('새벽', ALL, 0)[0]
    o_s = make_origins('단지')
    D_s = distance_table(o_s)
    pop_total = (o_s['이동약자'] + o_s['일반']).sum()

    def stress(cap_in, closed=None):
        # 한계 시험 한 번 = '정원을 바꾸거나 대피소를 닫은 상태'에서 배정을 다시 돌려 결과(못 들어가는 사람 등)를 돌려준다
        # cap_in = 대피소별 정원, closed = 닫을(파괴할) 대피소 번호 목록
        c = cap_in.copy()
        D = D_s
        if closed is not None and len(closed):
            c[closed] = 0.0                                      # 닫힌 대피소의 정원을 0으로 만든다
            D = D_s.copy()
            D[:, closed] = 1e7                                   # 닫힌 곳은 쓸 수 없다 (기존 방식도 가장 가까운 열린 곳으로)
        a_old, a_adult = assign_improved(o_s, D, c.copy(), weak_rules=True)
        r, _, _ = summarize(o_s, D, c, a_old, a_adult, OLD_AREA)
        return r

    # (1) 정원 일괄 축소
    scale_rows = []
    for sc in [1.0, 0.7, 0.5, 0.4, 0.3]:
        r = stress(cap_base * sc)
        scale_rows.append({'정원(%)': int(round(sc * 100)), '정원 합': r['정원 합'], '정원/인구(배)': r['정원 합'] / pop_total,
                           '기존_못 들어감': r['기존_못 들어감'], '김백정_못 들어감': r['김백정_못 들어감'],
                           '김백정_평균거리(m)': r['김백정_평균거리(m)'], '이송지원_인원': r['이송지원_인원']})
    stress_scale = pd.DataFrame(scale_rows).set_index('정원(%)')
    print(stress_scale.round(2).to_string())
    assert round(stress_scale.loc[100, '기존_못 들어감']) == round(fin['기존_못 들어감']) and round(stress_scale.loc[100, '김백정_못 들어감']) == 0

    # (2) 대피소 무작위 폐쇄
    open_ids = np.where(cap_base > 0.5)[0]
    close_rows = []
    for frac in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        olds, news, dist, caps = [], [], [], []
        for seed in range(20 if frac > 0 else 1):
            rng = np.random.default_rng(seed)                       # seed를 고정하면 같은 '무작위'가 다시 나온다 (결과를 재현할 수 있다)
            closed = rng.choice(open_ids, size=int(round(len(open_ids) * frac)), replace=False)
            r = stress(cap_base, closed)
            olds.append(r['기존_못 들어감']); news.append(r['김백정_못 들어감']); dist.append(r['김백정_평균거리(m)']); caps.append(r['정원 합'])
        close_rows.append({'닫은 대피소(%)': int(round(frac * 100)), '정원 합(평균)': np.mean(caps),
                           '기존_못 들어감(평균)': np.mean(olds), '김백정_못 들어감(평균)': np.mean(news),
                           '김백정_못 들어감(최악)': np.max(news), '김백정_평균거리(m)': np.mean(dist)})
    stress_close = pd.DataFrame(close_rows).set_index('닫은 대피소(%)')
    print()
    print(stress_close.round(1).to_string())
    assert round(stress_close.loc[0, '김백정_못 들어감(평균)']) == 0

    # (2-2) 국지 폐쇄: 한 구 전체, 또는 한 지점 주변이 한꺼번에 닫힐 때 (폭격·침수처럼 가까운 곳이 같이 당하는 경우)
    local_rows = []
    for gu_name in ['상당구', '서원구', '흥덕구', '청원구']:
        closed = np.where((shelter['구'] == gu_name).values & (cap_base > 0.5))[0]
        r = stress(cap_base, closed)
        local_rows.append({'경우': '%s 대피소 전부 닫음 (%d곳)' % (gu_name, len(closed)), '정원 합': r['정원 합'],
                           '기존_못 들어감(평균)': r['기존_못 들어감'], '김백정_못 들어감(평균)': r['김백정_못 들어감'],
                           '김백정_못 들어감(최악)': r['김백정_못 들어감'], '김백정_평균거리(m)': r['김백정_평균거리(m)']})
    for frac in [0.2, 0.3, 0.5]:
        olds, news, dist, caps = [], [], [], []
        for seed in range(20):
            rng = np.random.default_rng(100 + seed)
            c0 = rng.choice(open_ids)                                          # 무작위 한 대피소를 중심으로
            d0 = np.hypot(shelter['X'].values[open_ids] - shelter['X'].values[c0], shelter['Y'].values[open_ids] - shelter['Y'].values[c0])
            closed = open_ids[np.argsort(d0)[:int(round(len(open_ids) * frac))]]   # 가까운 곳부터 frac만큼 닫음
            r = stress(cap_base, closed)
            olds.append(r['기존_못 들어감']); news.append(r['김백정_못 들어감']); dist.append(r['김백정_평균거리(m)']); caps.append(r['정원 합'])
        local_rows.append({'경우': '한 지점 주변 %d%% 닫음 (20번)' % int(frac * 100), '정원 합': np.mean(caps),
                           '기존_못 들어감(평균)': np.mean(olds), '김백정_못 들어감(평균)': np.mean(news),
                           '김백정_못 들어감(최악)': np.max(news), '김백정_평균거리(m)': np.mean(dist)})
    # (2-3) 표적 파괴: 정원이 큰 대피소부터 N곳이 파괴될 때 (가장 아픈 곳부터 맞는 경우)
    by_cap = open_ids[np.argsort(-cap_base[open_ids])]       # 정원이 큰 순서로 대피소 번호를 줄 세운다 (앞의 N곳 = 가장 큰 N곳)
    for k_ in [5, 10, 20, 30]:
        r = stress(cap_base, by_cap[:k_])
        local_rows.append({'경우': '정원 큰 대피소부터 %d곳 파괴' % k_, '정원 합': r['정원 합'],
                           '기존_못 들어감(평균)': r['기존_못 들어감'], '김백정_못 들어감(평균)': r['김백정_못 들어감'],
                           '김백정_못 들어감(최악)': r['김백정_못 들어감'], '김백정_평균거리(m)': r['김백정_평균거리(m)']})
    # (2-4) 낮 시나리오: 정원만 낮 값으로 바꾼다 (인구는 거주지 그대로, 낮 인구 이동 자료는 없다)
    r = stress(effective_capacity('낮', ALL, 0)[0])
    local_rows.append({'경우': '낮 정원 (인구는 거주지 그대로)', '정원 합': r['정원 합'],
                       '기존_못 들어감(평균)': r['기존_못 들어감'], '김백정_못 들어감(평균)': r['김백정_못 들어감'],
                       '김백정_못 들어감(최악)': r['김백정_못 들어감'], '김백정_평균거리(m)': r['김백정_평균거리(m)']})
    stress_local = pd.DataFrame(local_rows).set_index('경우')
    print()
    print(stress_local.round(1).to_string())

    # (3) 한계 지점: 못 들어감이 처음 생기는 정원 비율
    lo, hi = 0.2, 1.0                                             # lo는 못 들어감 발생, hi는 전원 수용
    for _ in range(9):
        mid = (lo + hi) / 2
        if stress(cap_base * mid)['김백정_못 들어감'] > 1:
            lo = mid
        else:
            hi = mid
    break_scale = hi
    break_cap = cap_base.sum() * break_scale
    print()
    print('김백정이 버티는 가장 작은 정원: 지금의 %.0f%% (정원 %d명, 인구의 %.2f배)' % (break_scale * 100, break_cap, break_cap / pop_total))
    r_b = stress(cap_base * break_scale * 0.97)
    print('그 아래(%.0f%%)에서는 김백정 %d명, 기존 방식 %d명이 못 들어간다' % (break_scale * 97, r_b['김백정_못 들어감'], r_b['기존_못 들어감']))
    stress_out = pd.concat({'정원 일괄 축소': stress_scale.rename(columns={'정원(%)': '단계'}), '대피소 무작위 폐쇄': stress_close}, axis=0)

    # [3-8] 스탯카드
    shelter['배정_약자'] = det['a_old'].sum(axis=0)
    shelter['배정_일반'] = det['a_adult'].sum(axis=0)
    shelter['배정_합'] = shelter['배정_약자'] + shelter['배정_일반']
    shelter['배정_자리'] = shelter['배정_약자'] * det['size'] + shelter['배정_일반']      # 약자는 1.43명분
    shelter['혼잡률'] = shelter['배정_자리'] / np.maximum(shelter['실효_새벽'], 1)
    shelter['남은자리'] = shelter['실효_새벽'] - shelter['배정_자리']

    def stage_name(rate):
        if rate < 0.5:
            return '여유'
        if rate <= 0.8001:
            return '보통'
        if rate < 0.999:
            return '혼잡'
        return '만석'

    shelter['혼잡단계'] = shelter['혼잡률'].apply(stage_name)
    shelter['공습'] = '가능'
    shelter['핵'] = np.where(shelter['지하깊이'] >= 2, '가능(지하 2층 이상)', '가능(지하 1층)')
    shelter['화학'] = np.where(shelter['화학1km'] > 0, '부적합(지하)·주변 화학시설 ' + shelter['화학1km'].astype(str) + '곳', '부적합(지하)')
    shelter['약자접근'] = shelter['EV'].map({'여': '승강기 있음', '부': '승강기 없음', '미확인': '승강기 모름'})
    shelter['약자조건'] = shelter['약자접근'] + ' · 지하 ' + shelter['지하깊이'].astype(str) + '층'
    shelter['약자벌점(m)'] = weak_penalty(True)
    BIG_CUT = shelter['배정_합'].quantile(0.90)                      # 배정 인원 상위 10%의 경계
    cond = {'승강기 없음+약자': (shelter['EV'] == '부') & (shelter['배정_약자'] > 0.5),
            '승강기 유무 모름+약자': (shelter['EV'] == '미확인') & (shelter['배정_약자'] > 0.5),
            '새벽 개방 불확실': shelter['개방책임'].isin(['관리주체없음', '영업외폐쇄']),
            '배정 인원 상위 10%': shelter['배정_합'] >= BIG_CUT,
            '1996년 이전 준공': shelter['준공'] <= 1996,
            '주변 위험 높음': shelter['위험등급'] == '높음'}
    POINT = {'승강기 없음+약자': 2, '승강기 유무 모름+약자': 1, '새벽 개방 불확실': 2,
             '배정 인원 상위 10%': 2, '1996년 이전 준공': 1, '주변 위험 높음': 1}
    shelter['현장확인점수'] = sum(cond[k] * POINT[k] for k in POINT)
    shelter['배정_상위10%'] = cond['배정 인원 상위 10%']
    print('조건별 해당 대피소 (239곳 중)')
    for k in POINT:
        print('  %-14s +%d  %3d곳' % (k, POINT[k], cond[k].sum()))
    print('  (준공연도 없는 %d곳은 1996년 조건에 해당하지 않음)' % shelter['준공'].isna().sum())
    big_share = shelter.loc[cond['배정 인원 상위 10%'], '배정_합'].sum() / shelter['배정_합'].sum()
    print('배정 인원 상위 10%% = %d곳, 전체 배정 인원의 %.0f%%를 맡음 (%d명 이상)' % (cond['배정 인원 상위 10%'].sum(), big_share * 100, BIG_CUT))
    print('위험점수 분포:', shelter['위험점수'].value_counts().sort_index().to_dict())
    print('혼잡 단계:', shelter['혼잡단계'].value_counts().to_dict())
    print()
    print('현장 확인 1~5순위')
    print(shelter.sort_values(['현장확인점수', '수용인원'], ascending=False)[['구', '시설명', '현장확인점수', '실효비율', '약자접근', '개방책임']].head(5).round(2).to_string(index=False))

    # [3-8-1] 가점 민감도: 조건을 빼거나 점수·기준선을 바꿔도 상위 곳이 유지되나
    def rank_set(score, n):
        d = pd.DataFrame({'s': score, 'c': shelter['수용인원']}).sort_values(['s', 'c'], ascending=False)
        return set(d.index[:n])

    N_TOP = int((shelter['현장확인점수'] >= 3).sum())      # 앱에서 보여주는 3점 이상
    N_HEAD = int((shelter['현장확인점수'] >= 5).sum())     # 5점 이상
    base_top = rank_set(shelter['현장확인점수'], N_TOP)
    base_head = rank_set(shelter['현장확인점수'], N_HEAD)

    def score_with(point=None, drop=None, big_q=0.90):
        p = dict(POINT)
        if point:
            p.update(point)
        c = dict(cond)
        c['배정 인원 상위 10%'] = shelter['배정_합'] >= shelter['배정_합'].quantile(big_q)
        return sum(c[k] * (0 if drop == k else p[k]) for k in p)

    tests = [('모든 조건 1점', score_with(point={k: 1 for k in POINT})),
             ('주변 위험 조건 뺌', score_with(drop='주변 위험 높음')),
             ('배정 인원 조건 뺌', score_with(drop='배정 인원 상위 10%')),
             ('배정 인원 기준을 상위 20%로', score_with(big_q=0.80)),
             ('1996년 조건 뺌', score_with(drop='1996년 이전 준공')),
             ('새벽 개방 조건 뺌', score_with(drop='새벽 개방 불확실')),
             ('승강기 없음 조건 뺌', score_with(drop='승강기 없음+약자'))]
    sens_rows = [{'바꾼 것': name,
                  '상위 %d곳 중 겹침' % N_HEAD: len(base_head & rank_set(sc, N_HEAD)),
                  '상위 %d곳 중 겹침' % N_TOP: len(base_top & rank_set(sc, N_TOP))} for name, sc in tests]
    sens_score = pd.DataFrame(sens_rows).set_index('바꾼 것')
    print(sens_score.to_string())
    both = int((cond['새벽 개방 불확실'] & cond['1996년 이전 준공']).sum())
    print()
    print('주변 위험·배정 인원 조건은 빼거나 바꿔도 상위 %d곳 중 %d곳 이상 그대로' % (N_TOP, sens_score.iloc[[1, 2, 3]]['상위 %d곳 중 겹침' % N_TOP].min()))
    print('1996년·새벽 개방 조건을 빼면 상위 %d곳 중 %d곳만 남는다. 상위 곳은 이 둘이 함께 해당하는 곳(%d곳)이 대부분' % (
          N_TOP, max(sens_score.loc['1996년 조건 뺌', '상위 %d곳 중 겹침' % N_TOP], sens_score.loc['새벽 개방 조건 뺌', '상위 %d곳 중 겹침' % N_TOP]), both))
    print('승강기 없음 조건을 빼면 상위 %d곳 중 %d곳만 남는다. 상위 %d곳은 모두 승강기 없음 + 약자 배정' % (
          N_HEAD, sens_score.loc['승강기 없음 조건 뺌', '상위 %d곳 중 겹침' % N_HEAD], N_HEAD))
    print('-> 정확한 서열이 아니라 "노후 + 관리 주체 없음 + 승강기 없음이 겹친 곳"이라는 후보 목록으로 쓴다')

    # [3-9] 동별 취약도
    o = det['o']
    D = det['D']
    a_old = det['a_old']
    a_adult = det['a_adult']
    near = D.argmin(axis=1)
    blocked_share = np.maximum(0, 1 - det['cap'][near] / np.maximum(det['load0'][near], 1))   # 기존 방식에서 못 들어갈 확률
    far = walk_minutes(D, '이동약자') > MIN_LIMIT

    vul_rows = []
    for code_ in dong['코드']:
        idx = np.where(o['코드'].values == code_)[0]
        people = o['이동약자'].values[idx] + o['일반'].values[idx]
        got = a_old[idx].sum(axis=0) + a_adult[idx].sum(axis=0)
        vul_rows.append({
            '코드': code_,
            '수요압박': (people * blocked_share[idx]).sum() / people.sum(),
            '도보한계': (a_old[idx] * far[idx]).sum() / max(a_old[idx].sum(), 1),
            '대피소질': 1 - (got * shelter['실효비율'].values).sum() / max(got.sum(), 1),
            '이송지원': (a_old[idx] * far[idx]).sum(),
        })
    vul = pd.merge(dong[['코드', '구', '동', '총인구', '이동약자', '이동약자비율', '고령비율']], pd.DataFrame(vul_rows), on='코드')
    vul['약자비중'] = vul['이동약자비율'] / 100

    def minmax(col):
        return (col - col.min()) / (col.max() - col.min())

    WEIGHT = {'수요압박': 30, '약자비중': 25, '도보한계': 25, '대피소질': 20}
    vul['취약도'] = 0
    for c in WEIGHT:
        vul['취약도'] = vul['취약도'] + WEIGHT[c] * minmax(vul[c])
    vul['취약도'] = vul['취약도'].round(1)
    vul['순위'] = vul['취약도'].rank(ascending=False, method='min').astype(int)

    same = 0
    for c in WEIGHT:
        same = same + 25 * minmax(vul[c])
    top_a = set(vul.sort_values('취약도', ascending=False)['동'].head(10))
    top_b = set(vul.assign(s=same).sort_values('s', ascending=False)['동'].head(10))
    print('취약도 상위 10개 동')
    print(vul.sort_values('순위')[['순위', '구', '동', '취약도', '수요압박', '약자비중', '도보한계', '대피소질']].head(10).round(2).to_string(index=False))
    print()
    print('가중치를 25씩 똑같이 둬도 상위 10개 중 겹치는 동: %d개' % len(top_a & top_b))

    # [3-10] 동별 안내 만들기
    names = shelter['시설명'].values

    def top_shelters(alloc, idx, n, who):
        amount = alloc[idx].sum(axis=0)
        picked = []
        for j in np.where(amount > 0.5)[0]:
            d = (alloc[idx][:, j] * D[idx][:, j]).sum() / alloc[idx][:, j].sum()
            picked.append((d, j))
        picked.sort()
        out = []
        for d, j in picked[:n]:
            out.append({'대피소': names[j], '거리': round(d), '도보분': int(round(round(d) / SPEED[who] / 60)),
                        '인원': round(amount[j]), '혼잡단계': shelter['혼잡단계'].iloc[j], 'j': j})
        return out

    def guide_text(row, gen, weak, far_n, moved_first):
        text = '[김백정] %s %s 대피 안내' % (row['구'], row['동'])
        text = text + '\n일반 주민'
        for k, g in enumerate(gen):
            text = text + '\n  %d순위 %s (%dm, 걸어서 약 %d분, %s)' % (k + 1, g['대피소'], g['거리'], g['도보분'], g['혼잡단계'])
        text = text + '\n어르신·장애인 (승강기 없거나 모르는 곳은 뒤로)'
        for k, g in enumerate(weak):
            text = text + '\n  %d순위 %s (%dm, 걸어서 약 %d분, %s)' % (k + 1, g['대피소'], g['거리'], g['도보분'], shelter['약자조건'].iloc[g['j']])
        if moved_first:
            text = text + '\n가장 가까운 대피소는 이미 정원이 차서 위 대피소로 배정되었습니다.'
        if len(gen) > 0 and gen[0]['도보분'] > MIN_LIMIT:
            text = text + '\n일반 주민도 걸어서 %d분이 넘습니다. 경보가 울리면 바로 출발하고, 차량 이용을 미리 정해 두세요.' % MIN_LIMIT
        if far_n > 0.5:
            text = text + '\n걸어서 %d분 안에 갈 수 없는 이동약자 약 %d명: 지금 보호자와 이동 수단(차량·주민센터 지원)을 정해 두세요.' % (MIN_LIMIT, far_n)
            text = text + '\n※ 등록된 보호자에게도 같은 내용이 전달됩니다.'
        return text

    guide_rows = []
    for _, row in dong.iterrows():
        idx = np.where(o['코드'].values == row['코드'])[0]
        gen = top_shelters(a_adult, idx, 3, '일반')
        weak = top_shelters(a_old, idx, 2, '이동약자')
        far_n = (a_old[idx] * far[idx]).sum()
        centroid = np.where((o['코드'].values == row['코드']) & (o['종류'].values != '아파트단지'))[0][0]
        first_near = D[centroid].argmin()
        moved_first = first_near not in [g['j'] for g in gen + weak]
        rec = {'코드': row['코드'], '구': row['구'], '동': row['동'], '총인구': row['총인구'], '이동약자': row['이동약자'],
               '가장가까운대피소': names[first_near], '이송지원': round(far_n), '보호자안내': far_n > 0.5,
               '안내문': guide_text(row, gen, weak, far_n, moved_first)}
        for k in range(3):
            rec['일반_%d순위' % (k + 1)] = gen[k]['대피소'] if k < len(gen) else ''
            rec['일반_%d_도보분' % (k + 1)] = gen[k]['도보분'] if k < len(gen) else np.nan
        for k in range(2):
            rec['약자_%d순위' % (k + 1)] = weak[k]['대피소'] if k < len(weak) else ''
            rec['약자_%d_도보분' % (k + 1)] = weak[k]['도보분'] if k < len(weak) else np.nan
        guide_rows.append(rec)
    guide = pd.DataFrame(guide_rows)
    guide = pd.merge(guide, vul[['코드', '취약도', '순위', '수요압박', '약자비중', '도보한계', '대피소질']], on='코드')
    guide = pd.merge(guide, dong[['코드', '위도', '경도', '고령비율', '이동약자비율']], on='코드')

    def show_guide(dong_name):
        r = guide[guide['동'] == dong_name]
        if len(r) == 0:
            print('그런 동이 없습니다. 예: 내덕1동, 용암1동, 미원면')
            return
        print(r['안내문'].iloc[0])

    # dong_name = input('동 이름을 입력하세요 (예: 내덕1동): ')   # 코랩에서 직접 입력해 보려면 이 줄의 #을 지움
    dong_name = '내덕1동'
    show_guide(dong_name)
    print()
    show_guide('미원면')

    # [3-11] 발표용 숫자
    apt_park = shelter['유형'] == '주거주차장'
    print('아파트 주차장', apt_park.sum(), '곳 중 새벽에 꽉 차는 곳', (shelter.loc[apt_park, '차량점유_새벽'] >= 0.999).sum(), '곳')
    print('세대수를 못 맞춘 아파트 주차장(중앙값으로 채움):', (apt_park & shelter['세대수'].isna()).sum(), '곳')
    for nm, dn in [('삼일아파트 전체 동의 지하주차장 1층', '내덕1동'), ('청주힐즈파크푸르지오 전체 동의 지하주차장 1층', None)]:
        r = shelter[(shelter['시설명'] == nm) & ((shelter['동'] == dn) if dn else True)]
        if len(r) > 0:
            r = r.iloc[0]
            print('%s | 준공 %s, 세대 %s, 주차면 %.0f, 새벽 차량 %.0f대, 점유 %.0f%%, EV %s, %s | 서류 %d -> 실효 %d (%.0f%%)' % (
                nm, r['준공'], r['세대수'], r['면적'] / M2_PER_CAR, r['세대수'] * CAR_PER_HH * HOME['새벽'], r['차량점유_새벽'] * 100,
                r['EV'], r['개방책임'], r['수용인원'], r['실효_새벽'], r['실효비율'] * 100))

    prev = None
    for i in range(3):
        v = stage_table.iloc[i]['정원 합']
        print(stage_table.index[i], round(v / 10000, 1), '만' if prev is None else '(%.1f만)' % ((v - prev) / 10000))
        prev = v

    all_far = []
    for code_ in dong['코드']:
        idx = np.where((o['코드'].values == code_) & (o['이동약자'].values > 0.5))[0]
        if len(idx) > 0 and far[idx].all(axis=1).all():
            all_far.append(dong.loc[dong['코드'] == code_, '동'].iloc[0])
    print('동 전체 이동약자가 15분 밖인 곳:', all_far)

    top5p = shelter[shelter['현장확인점수'] >= 5]
    print('현장 확인 5점 이상 %d곳 중 동별:' % len(top5p), top5p['동'].value_counts().to_dict())
    b2 = shelter[(shelter['동'] == '복대2동') & (shelter['현장확인점수'] >= 6)]
    print('복대2동 6점 이상', len(b2), '곳, 준공', b2['준공'].min(), '~', b2['준공'].max(), ', 실효비율', b2['실효비율'].round(2).unique())

    nd = dong.loc[dong['동'] == '내덕1동', '코드'].iloc[0]
    idx = np.where(o['코드'].values == nd)[0]
    for i in idx:
        j = D[i].argmin()
        print('내덕1동 출발점', o.loc[i, '종류'], round(o.loc[i, '이동약자'] + o.loc[i, '일반']), '명 -> 가장 가까운', names[j],
              '| 그곳 기존 몰림', round(det['load0'][j]), '/ 실효', round(det['cap'][j]))
    print('내덕1동 인구', dong.loc[dong['코드'] == nd, '총인구'].iloc[0], '/ 이동약자', dong.loc[dong['코드'] == nd, '이동약자'].iloc[0])
    print('기존 방식 약자 15분 안 %.1f%% / 김백정 %.1f%% / 0.7 m/s면 %.1f%%' % (fin['기존_약자 15분 안(%)'], fin['약자_15분 안(%)'], sens.loc['기본 + 약자 0.7 m/s', '약자_15분 안(%)']))
    print('구별 장애인 비율(%):', gu.set_index('구')['장애인비율'].to_dict())

    # [5-1] 저장
    from datetime import date
    card_cols = ['구', '동', '시설명', '주소', '유형', '면적', '수용인원', '실효_새벽', '실효_낮', '실효비율', '차량점유_새벽',
                 '감점_차량', '감점_집기', '세대수', '준공', 'EV', '약자접근', '약자조건', '약자벌점(m)', '개방책임', '도로등급',
                 '사고300', '보행사고300', '화학1km', '위험점수', '위험등급', '대형시설', '지하깊이', '공습', '핵', '화학',
                 '기존_몰림', '몰림배율', '배정_약자', '배정_일반', '배정_합', '배정_자리', '남은자리', '혼잡률', '혼잡단계', '현장확인점수', '위도', '경도']
    card = shelter[card_cols].copy()
    for c in ['실효_새벽', '실효_낮', '기존_몰림', '배정_약자', '배정_일반', '배정_합', '배정_자리', '남은자리']:
        card[c] = card[c].round().astype(int)
    for c in ['실효비율', '차량점유_새벽', '감점_차량', '감점_집기', '몰림배율', '혼잡률']:
        card[c] = card[c].round(3)
    card.to_csv(os.path.join(OUT, '결과_대피소_스탯카드.csv'), index=False, encoding='utf-8-sig')

    # 배정표: 동 x 대상 x 대피소 (단지 출발점은 동으로 합침)
    plan_rows = []
    for who, alloc in [('일반', a_adult), ('이동약자', a_old)]:
        for code_ in dong['코드']:
            idx = np.where(o['코드'].values == code_)[0]
            amount = alloc[idx].sum(axis=0)
            for j in np.where(amount > 0.5)[0]:
                d = (alloc[idx][:, j] * D[idx][:, j]).sum() / amount[j]
                minutes = int(round(round(d) / SPEED[who] / 60))
                state = '걸어서 가능'
                if minutes > MIN_LIMIT:
                    state = '이송 지원 필요' if who == '이동약자' else '15분 넘음(바로 출발)'
                plan_rows.append({'코드': code_, '대상': who, '대피소': names[j], '인원': round(amount[j]), '거리': round(d),
                                  '도보분': minutes, '상태': state, '대피소위도': shelter['위도'].iloc[j], '대피소경도': shelter['경도'].iloc[j]})
    plan = pd.merge(dong[['코드', '구', '동']], pd.DataFrame(plan_rows), on='코드')
    plan = plan.sort_values(['구', '동', '대상', '거리'])
    plan.to_csv(os.path.join(OUT, '결과_배정표.csv'), index=False, encoding='utf-8-sig')

    guide.round(3).to_csv(os.path.join(OUT, '결과_동별_안내와_취약도.csv'), index=False, encoding='utf-8-sig')
    stage_table.round(2).to_csv(os.path.join(OUT, '결과_단계별.csv'), encoding='utf-8-sig')
    compare.to_csv(os.path.join(OUT, '결과_기존vs김백정.csv'), encoding='utf-8-sig')
    sens.round(2).to_csv(os.path.join(OUT, '결과_민감도.csv'), encoding='utf-8-sig')
    stress_scale.round(2).to_csv(os.path.join(OUT, '결과_스트레스_정원축소.csv'), encoding='utf-8-sig')
    stress_close.round(2).to_csv(os.path.join(OUT, '결과_스트레스_폐쇄.csv'), encoding='utf-8-sig')
    stress_local.round(2).to_csv(os.path.join(OUT, '결과_스트레스_국지폐쇄.csv'), encoding='utf-8-sig')
    Pd = pd.DataFrame({'항목': ['한계 정원 비율(%)', '한계 정원 합', '인구'], '값': [round(break_scale * 100, 1), round(break_cap), round(pop_total)]})
    Pd.to_csv(os.path.join(OUT, '결과_스트레스_한계점.csv'), index=False, encoding='utf-8-sig')

    region = dong.groupby('구')[['총인구', '65세이상', '이동약자']].sum()
    region['대피소'] = shelter.groupby('구').size()
    region['서류정원'] = shelter.groupby('구')['수용인원'].sum()
    region['실효정원'] = shelter.groupby('구')['실효_새벽'].sum().round()
    region['서류 수용률(%)'] = (region['서류정원'] / region['총인구'] * 100).round(1)
    region['실효 수용률(%)'] = (region['실효정원'] / region['총인구'] * 100).round(1)
    region['이송지원'] = vul.groupby('구')['이송지원'].sum().round()
    region.to_csv(os.path.join(OUT, '결과_구별요약.csv'), encoding='utf-8-sig')

    info = pd.DataFrame({'항목': ['생성일', '대피소', '동', '인구', '시나리오', '배정'],
                         '값': [str(date.today()), '%d곳 (행안부 사용중)' % len(shelter), '%d개 읍면동' % len(dong),
                               '%d명 (2026.10)' % dong['총인구'].sum(), '새벽, 실효 정원', FINAL]})
    info.to_csv(os.path.join(OUT, '결과_정보.csv'), index=False, encoding='utf-8-sig')
    print('저장:', sorted(os.listdir(OUT)))

    # [5-2] 검증 (계획서 10장): 하나라도 틀리면 여기서 멈춤
    total_people = dong['총인구'].sum()
    assert len(shelter) == 239 and shelter['id'].notna().all()                       # 짝짓기 누락 없음
    assert not shelter[['실효_새벽', '위험점수', '유형', '도로등급', '개방책임']].isna().any().any()   # 계산 열 결측 없음
    assert (shelter['실효_새벽'] <= shelter['수용인원'] + 1e-6).all()                 # 실효 정원은 서류보다 클 수 없음
    assert (shelter['실효_새벽'] >= shelter['수용인원'] * FLOOR - 1e-6).all()        # 최저선 30% 지킴
    assert abs(o['이동약자'].sum() + o['일반'].sum() - total_people) < 1               # 출발점을 바꿔도 인구 그대로
    assert abs(assigned.sum() - total_people) < 1                                      # 전원 배정
    assert (shelter['배정_자리'] <= shelter['실효_새벽'] + 1).all()                     # 정원 넘게 배정 안 함 (약자 1.43명분 포함)
    assert abs(plan['인원'].sum() - total_people) < 50                                 # 배정표 합 = 인구 (반올림 오차)
    assert guide['안내문'].str.len().min() > 0 and len(guide) == 43
    print('검증 통과: 짝짓기 239곳, 결측 0, 인구 보존, 정원 초과 0, 동 43개 안내 생성')

    return dict(locals())
