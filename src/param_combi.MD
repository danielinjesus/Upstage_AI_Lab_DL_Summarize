# [파라미터 조합 테스트]
- 각자 테스트 해본/예정인 파라미터 조합을 기록해두면 좋을 것 같습니다. 
- 테스트 완료되면 좋은 궁합도 나중에 공유할 수 있으면 좋을 것 같습니다. 


### 1차
- 조합:
    - batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
    - warmup_ratio = trial.suggest_uniform("warmup_ratio", 0.05, 0.3)  
    - weight_decay = trial.suggest_uniform("weight_decay", 0.01, 0.1)  
    - num_train_epochs = trial.suggest_int("num_train_epochs", 5, 20)  
    - learning_rate = trial.suggest_loguniform("learning_rate", 1e-6, 1e-4) 
    - gradient_accumulation_steps = trial.suggest_int("gradient_accumulation_steps", 1, 4) 
    - lr_scheduler_type = trial.suggest_categorical("lr_scheduler_type", ["linear", "cosine", "constant"]) 
- 결과: 
    - 진행 중


### 2차 
- 조합:
    - "learning_rate": [5e-5, 1e-6]
    - "gradient_accumulation_steps": [1, 2]
    - "num_beams": [4, 6]
    - "no_repeat_ngram_size": [2, 3]
    - "length_penalty": [1.0, 1.2]
    - "max_length": [100, 150]
    - "min_length": 20
- 결과: 
    - 진행 중
    - 우선 gradient_accumulation_steps = 2는 1보다 성능이 좋아보임. 
    - max_length = 100/150 차이는 없어보임. 

