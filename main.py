"""⑤ 실행 (main.py): 공급 -> 수요 -> 분석 -> 시각화 순서로 전부 실행한다.

실행:  python main.py
결과:  결과/ 폴더 (csv, 그래프 png, 지도 html), data/ 폴더에 정제 파일 3개
"""
import supply
import demand
import analysis
import visualize


def main():
    print('=== ① 공급 집계 (대피시설) ===')
    shelter = supply.run()

    print('\n=== ② 수요 집계 (인구·이동약자) ===')
    dong, gu = demand.run(shelter)

    print('\n=== ③ 분석 (실효 정원·배정·취약도) ===')
    result = analysis.run(shelter, dong, gu)

    print('\n=== ④ 시각화 (그래프·지도) ===')
    visualize.run(result)

    print('\n끝. 결과/ 폴더를 확인하세요.')


if __name__ == '__main__':
    main()
