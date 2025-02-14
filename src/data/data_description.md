1. 원본 파일
    - train.csv
    - dev.csv
    - test.csv

2. #스페셜토큰# 정리 파일
    - train_sj.csv
    - dev_sj.csv
    
    - train_dh.csv
    - dev_dh.csv

3. train.csv 'topic' 컬럼 정리 파일
    - train_dh_v1.csv

4. train_dh_v2.csv : train_dh_v1.csv에서 'summary'기준 중복 16개 행 삭제. 파이썬. (점수 상승)
5. train_dh_v3.csv : train_dh_v2.csv에서 부정확한 요약 197개 삭제 (Solar groundness-check api) (점수 상승)
6. train_dh_v3-1.csv: fname 11186이 중복인 것을 우연히 발견하여 삭제
6. train_dh_v4.csv : train_dh_v3.csv에서 solar-mini를 활용해 부정확한 300개 삭제 (점수 하락)
7. full_data_12941_v2.csv : 외부데이터 35만 건 중에 다음 기준으로 12천여건 추출
    1) 대화문 길이 800 미만
    2) 요약문 길이 50초과 80미만    
    3) 요약문/대화문 비율 0.13초과 0.21미만
    4) 외부데이터 기준 스페셜토큰 포함 대화문 제거
    5) 대화문에 발화자 토큰 형식 추가
8. train_dh_v6.csv
11. test 데이터에 topic 컬럼 추가
    - test_add_topic.csv
    - dahye/add_topic.ipynb: topic 추가 로직

12. 영어 번역 데이터
    - train_dh_v2_eng_cleaned.csv   (데이터 누락 : 200개)
    - test_eng.csv
    - dev_dh_eng.csv