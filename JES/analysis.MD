# Rouge에 대한 분석
## Rouge 1
- 설명
    - 단일 단어(unigram) 기반의 평가 지표
    - 핵심 단어가 잘 반영되어 있는지 확인 할 수 있음 
    - 문장 길이가 길어질 수록 정확도가 떨어짐
- 개선 방법
    - 데이터 전처리 시, 주요 키워드(명사, 동사, 형용사 등) 추출하고 가중치 부여?
    - TF-IDF로 추출 가능
    - 주요 단어만 포함된 문장을 추가해서 학습 데이터에 포함?

## Rouge 2
- 설명
    - 2개의 단어(bigram) 기반의 평가 지표
    - 문맥적 연관성과 구문 구조 평가를 하여 문장 전체의 평가를 할 수 있음
- 개선 방법
    - Dependency Parsing 활용하여 문장 구조 평가 가능
    - 유사 문맥 데이터셋 추가가 가능하면 좋을수도

## Rouge L
- 설명
    - 최장 공통 부분 문자열(Longest Common Subsequence) 기반의 평가 지표
    - 문장 전체의 평가를 할 수 있음
    - 문장 흐름과 문법적으로 자연스러운 문장을 생성하는 것을 평가할 수 있음
- 개선 방법
    - llm이용시, 대화 흐름을 시간순, 또는 다른 문맥 순으로 정렬하여 요약하게 하는 것도 한 방법
    - Longest Common Subsequence 추출 방법 활용

# 평가 지표
- Rouge
- BLEU
- METEOR
- sbert
- exact match
- semantic similarity metrics
- BERTScore
- Entity specific accuracy - 매뉴얼 

# 모델 
## facebook/bart-large-xsum, google/pegasus-xsum, microsoft/DialoGPT, allenai/longformer
## Bloom, llama2, falcon
## KoBART, KoGPT, mT5, BLOOM, KoAlpaca
## sbert

![alt text](image.png)

- BART
    - facebook/bart-large-cnn
    - facebook/bart-large-xsum
- T5
    - t5-small, t5-base, t5-large, t5-3b-lm-adapt
- Pegasus
    - google/pegasus-xsum
    - google/pegasus-cnn_dailymail
- Dialogue 모델
    - DialoGPT
        - microsoft/DialoGPT-small, microsoft/DialoGPT-medium, microsoft/DialoGPT-large
    - longformer
        - allenai/longformer-base-4096
        - allenai/longformer-large-4096
    - gpt3.5/4 
- Hugging llm
    - Bloom
        - bigscience/bloom, bloom-7b1
    - Falcon
        - falcon-7b, falcon-40b
    - Llama 2
    - OPT  
        - opt-2.7b, opt-6.7b 등
- 기타
    - BERTSUM
    - DistilBERT
    - mT5


# PRED vs. GOLD
- 주요 이벤트, 토픽에 대한 정보를 pred는 간략하게 표현하거나 생략하는 경우가 많음
    - 주요 이벤트, 토픽에 대한 정보를 잘 반영하도록, train/val 데이터셋에서 topic 컬럼을 활용 가능할수도 
- 역할과 행위에 대한 구체성이 부족하고, 대화 상대의 역할을 바꾸거나 행동을 생략하는 경우가 많음
    - 화자 간의 의도/역할을 잘 반영하도록 해야하는데.. 
    - 역할에 더 집중하여 증강, 학습이 가능할지 
    - 역할 임베딩 추가 
    - 역할 mismatch에 대한 loss function 추가 
- 동일한 문장의 반복이 간혹 있음 
- 맥락 파악 
    - sentence attention, hierarchical attention 활용 


# 추가 고려
- 대화, 요약, 토픽 각각에 special token 추가 
- 데이터 증강 
    - 추가 데이터셋 찾는 것도 한 방법 
    - train 데이터 셋에 있는 topic 컬럼을 활용하여 학습 데이터 증강 
- 중복 문장 방지 
    - coverage loss 
        - 중복된 문장을 생성하는 것을 방지하고 다양한 중요 정보를 포함하도록
    - copy mechanism, coverage mechanism 활용
- speaker-intent-tagging 
    - 화자 간의 의도/역할을 잘 반영하도록 추가하는 방법도
- 추론 후처리 
    - 추론 후 생성된 문장에 대한 후처리로, 반복문장, 문법적 오류 등을 수정하는 방법
- 모델 내재 성능을 올리기 위한 방법
    - rouge 점수 기반 rewarded learning 
    - beam search, repetition penalty
    - learning rate, gradient accumulation steps, batch size 조합 찾기

- TOPIC 컬럼 활용 
    - 학습 데이터셋에 6526개 토픽이 있음
    - 클러스터링(kmean, hierarchical clustering)
        - 클러스터 토큰을 추가 (토픽1, 토픽2, 토픽3)하고 학습 
    - 임베딩(TF-IDF, sentence-bert)
        - 토픽을 임베딩해버리는 건데, 대화와 토픽을 각각 임베딩해서 학습 
    - 모든 토픽에 토큰을 정의해서 소프트 프롬프트로 활용
        - 의료, 건강, 돈, 음식, 취미 등 
    - 토픽 클래시파잉 구현으로 맥락 파악 확인 가능 
    - 데이터가 적은 토픽은 
        - back-translation , semantic paraphrasing 으로 증강 
    - 토픽 별 rouge 평가 
        - 토픽 별로 평가하여 토픽 별로 모델 성능 평가 가능 
