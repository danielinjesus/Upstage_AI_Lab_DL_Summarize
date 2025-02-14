허깅페이스 모델 / Transformer 강의
    1. [외부 데이터셋 규정]  외부 데이터셋은 기본적으로 허용
    2. 백트렌스레이션
    3. 파인튜닝
        a. GPU부족
            i. LoRA fine-tuning
            ii. QLoRA (양자화. Quantized)
    4. 종모양을 구현하기+쪼 복제
    5. Topic 군집화하기
        a. 6천개를 군집화하여 퉁친다.
            i. DBScan / Clustering / K-Means
            ii. 테스트 set의 분류별 비율을 따라간다.
            iii. 불균형이 너무 심한 건 완화할 필요가 있고.
    6. 고용량 모델을 다운받아 보자
    7. 톤앤 매너를 말투를 복제할 수 있는 "Paraphrasing Model"
        ○ Hugging Face Models: Hugging Face의 Transformers 라이브러리에 포함된 T5, BART 같은 모델은 fine-tuning을 통해 특정 스타일이나 어투에 맞춰 텍스트를 변환하도록 훈련될 수 있습니다
        a. LLM 활용
    8. 중복대화가 있다
        a. 중복되어 있는 경우??? 유사도 측정 대화도
    9. 속도가 느릴 때
        a.  nproc (리눅스)

챗세션 / Gemini : 1.5LM, Thinking2.0 (송주은님)

KoBART 모델 자체 성능이 별론데, 다른 모델로 한다고 오르지는 않을 것 같다.
번역체가 어색해서, 메모리가 부족하고. 원문



    



    
신다혜 
    1. 엑셀 쓰기
    
    sample_dialogue1=row['dialogue'];sample_summary1=row['summary']
            f1_average=inference(sample_dialogue1,sample_summary1);
            print(f"train_index:{trn_idx}\t");print("f1_score:{f1_average}\n");print(f"Sample Dialogue1:{sample_dialogue1}\n");print(f"Sample Summary1:{sample_summary1}\n")
            with open(val_path, mode='a', newline='', encoding='utf-8-sig') as file:
                writer = csv.writer(file).writerow([row['fname'], round(f1_average, 2)])
            wandb.log({"train_number":trn_idx,"f1_item":f1_average})
    2. 예외처리해서, 중단 안 되도록, 재실행
    
