"""④ 시각화 (visualize.py): ③ 결과 -> 그래프 5장(png) + 지도(folium html).

그래프는 matplotlib, 지도는 folium. 결과는 결과/ 폴더에 저장된다."""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from config import OUT, GRAY, BLUE, ORANGE


def run(ctx):
    # analysis.run()이 돌려준 값 중 그래프에 쓰는 것을 꺼낸다
    compare = ctx['compare']
    dong = ctx['dong']
    guide = ctx['guide']
    shelter = ctx['shelter']
    stage_table = ctx['stage_table']
    vul = ctx['vul']
    # [4-1] 그래프 1: 서류 정원 -> 실효 정원 (새벽)
    labels = ['서류 정원', '− 차량', '− 집기 (= 실효 정원)']
    values = []
    for i in range(3):
        values.append(stage_table.iloc[i]['정원 합'] / 10000)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    bars = ax.bar(labels, values, color=[GRAY] + [BLUE] * 2, width=0.6)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 3, '%.0f만' % v, ha='center', fontsize=10)
    ax.axhline(dong['총인구'].sum() / 10000, color='black', linestyle='--', linewidth=1, label='청주 인구 %.1f만 명' % (dong['총인구'].sum() / 10000))
    ax.set_ylabel('수용 가능 인원 (만 명)')
    ax.set_title('새벽 경보 때 실제로 쓸 수 있는 자리는 서류의 %.0f%%' % (values[-1] / values[0] * 100))
    ax.legend(frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, '그래프1_실효정원.png'), dpi=200)
    plt.close()
    # [4-2] 그래프 2: 기존 방식 vs 김백정 (5단계)
    items = [('못 들어가는 사람 (만 명)', compare.iloc[0] / 10000, '%.1f'),
             ('정원 넘친 대피소 (곳)', compare.iloc[1], '%d'),
             ('승강기 없거나 모르는 곳에 간 약자 (명)', compare.iloc[4] + compare.iloc[5], '%d')]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, (title, v, fmt) in zip(axes, items):
        vals = [v['기존 방식'], v['김백정']]
        ax.bar(['기존 방식', '김백정'], vals, color=[GRAY, BLUE], width=0.55)
        for x, y in enumerate(vals):
            ax.text(x, y, fmt % y, ha='center', va='bottom', fontsize=11)
        ax.set_title(title, fontsize=11)
        ax.set_yticks([])
        ax.spines[['top', 'right', 'left']].set_visible(False)
    fig.suptitle('같은 데이터, 같은 새벽: 가까운 곳으로만 가면 %.0f만 명이 못 들어가고, 김백정은 0명' % (compare.iloc[0]['기존 방식'] / 10000))
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, '그래프2_기존vs김백정.png'), dpi=200)
    plt.close()
    # [4-3] 그래프 3: 요소를 하나씩 더할 때 (0~5단계)
    short = ['0 최종본', '1 차량', '2 집기', '3 출발점', '4 배정개선', '5 약자조건']
    part = stage_table.iloc[:6]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    axes[0].plot(short, part['기존_못 들어감'] / 10000, marker='o', color=GRAY, linewidth=2)
    axes[0].set_title('기존 방식: 못 들어가는 사람 (만 명)')
    axes[1].plot(short, part['김백정_평균거리(m)'], marker='o', color=BLUE, linewidth=2)
    axes[1].set_title('김백정: 평균 이동거리 (m), 못 들어가는 사람은 모든 단계 0명')
    for ax in axes:
        ax.tick_params(axis='x', rotation=30, labelsize=9)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, '그래프3_단계별.png'), dpi=200)
    plt.close()
    # [4-4] 그래프 4: 구별 이송 지원 대상 (동 / 읍·면)
    vul['지역'] = np.where(vul['동'].str.endswith('읍') | vul['동'].str.endswith('면'), '읍·면', '동')
    pv = vul.pivot_table(index='구', columns='지역', values='이송지원', aggfunc='sum', fill_value=0)
    pv = pv.reindex(['상당구', '서원구', '흥덕구', '청원구'])
    for c in ['읍·면', '동']:
        if c not in pv.columns:
            pv[c] = 0
    weak_gu = dong.groupby('구')['이동약자'].sum().reindex(pv.index)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(pv.index, pv['읍·면'], color=ORANGE, label='읍·면')
    ax.bar(pv.index, pv['동'], bottom=pv['읍·면'], color=BLUE, label='동')
    for i, g in enumerate(pv.index):
        t = pv.loc[g, '읍·면'] + pv.loc[g, '동']
        ax.text(i, t, '%s명\n(이동약자의 %.1f%%)' % (format(int(round(t)), ','), t / weak_gu[g] * 100), ha='center', va='bottom', fontsize=9)
    ax.set_ylabel('이송 지원 대상 (명)')
    ax.set_title('걸어서 15분 안에 못 가는 이동약자: %s명' % format(int(round(pv.values.sum())), ','))
    handles, labels_ = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels_[::-1], frameon=False)
    ax.set_ylim(0, pv.sum(axis=1).max() * 1.25)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, '그래프4_구별_이송지원.png'), dpi=200)
    plt.close()
    # [4-5] 그래프 5: 취약도 상위 10개 동
    t10 = vul.sort_values('취약도', ascending=False).head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(t10['구'] + ' ' + t10['동'], t10['취약도'], color=BLUE)
    for i, v in enumerate(t10['취약도']):
        ax.text(v + 1, i, '%.1f' % v, va='center', fontsize=9)
    ax.set_xlabel('취약도 (0~100)')
    ax.set_title('취약도 상위 10개 동 (수요 압박 30 · 약자 비중 25 · 도보 한계 25 · 대피소 질 20)')
    ax.set_xlim(0, 105)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, '그래프5_취약도_상위10.png'), dpi=200)
    plt.close()
    # [4-6] 지도 (folium, 코랩에서 실행). 바탕 지도는 Esri 회색 지도 (OSM은 코랩에서 403, CartoDB는 이제 API 키 필요)
    ESRI = 'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_%s/MapServer/tile/{z}/{y}/{x}'
    try:
        import folium
        m = folium.Map(location=[36.64, 127.49], zoom_start=11, tiles=None)
        folium.TileLayer(ESRI % 'Base', attr='Esri', name='바탕', max_native_zoom=13, max_zoom=18).add_to(m)
        folium.TileLayer(ESRI % 'Reference', attr='Esri', name='지명', overlay=True, max_native_zoom=13, max_zoom=18).add_to(m)
        for _, r in shelter.iterrows():
            rate = r['실효비율']
            color = '#c0392b' if rate < 0.5 else ('#e08a00' if rate < 0.7 else '#2563a6')
            popup = '%s<br>서류 %d명 → 실효 %d명 (%.0f%%)<br>배정 %d명 · %s<br>약자: %s · 새벽 개방: %s<br>현장 확인 %d점' % (
                r['시설명'], r['수용인원'], r['실효_새벽'], rate * 100, r['배정_합'], r['혼잡단계'], r['약자조건'], r['개방책임'], r['현장확인점수'])
            folium.CircleMarker([r['위도'], r['경도']], radius=3 + min(9, r['수용인원'] / 4000), color=color, fill=True,
                                fill_opacity=0.7, popup=folium.Popup(popup, max_width=300)).add_to(m)
        for _, r in guide[guide['보호자안내']].iterrows():
            folium.Marker([r['위도'], r['경도']], icon=folium.Icon(color='purple', icon='info-sign'),
                          popup='%s: 이송 지원 대상 약 %d명 (취약도 %d위)' % (r['동'], r['이송지원'], r['순위'])).add_to(m)
        m.save(os.path.join(OUT, '지도_대피소_실효정원.html'))

    except ImportError:
        print('folium이 없습니다. 코랩에서는 바로 됩니다.')

