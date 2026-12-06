"""공통 설정: 폴더, 색, 한글 글꼴. (코드 맨 위에서 한 번만 불러온다)"""
import os
import sys

import matplotlib
matplotlib.use('Agg')                      # 화면 없이 그림 파일만 만든다 (서버·코랩·로컬 모두 동작)
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

if 'google.colab' in sys.modules:           # 코랩이면 한글 글꼴(나눔고딕)을 먼저 설치 -> 그래프 한글 깨짐 방지
    os.system('apt-get -qq install fonts-nanum > /dev/null 2>&1')

for f in fm.findSystemFonts():
    if 'NanumGothic' in f or 'NotoSansCJK' in f or 'Malgun' in f or 'malgun' in f:
        fm.fontManager.addfont(f)
        plt.rcParams['font.family'] = fm.FontProperties(fname=f).get_name()
        break
plt.rcParams['axes.unicode_minus'] = False

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, 'data')          # 입력 파일 폴더 (정제 파일도 여기에 저장)
OUT = os.path.join(BASE, '결과')            # 결과 저장 폴더
os.makedirs(OUT, exist_ok=True)

GRAY = '#8a8a8a'    # 기존 방식
BLUE = '#257de0'    # 김백정
ORANGE = '#f47230'  # 읍·면 지역
