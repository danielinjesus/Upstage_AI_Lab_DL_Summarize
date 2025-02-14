
import pandas as pd
import os
import re
import json
import yaml
from glob import glob
from tqdm import tqdm
from pprint import pprint
import torch
import pytorch_lightning as pl
from rouge import Rouge # 모델의 성능을 평가하기 위한 라이브러리입니다.

from torch.utils.data import Dataset , DataLoader
from transformers import AutoTokenizer, BartForConditionalGeneration, BartConfig
from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer
from transformers import Trainer, TrainingArguments
from transformers import EarlyStoppingCallback

import wandb

from datetime import datetime
import pytz

# from sklearn.model_selection import KFold


########################################################
# 기본 설정
########################################################
curr_time = datetime.now(pytz.timezone('Asia/Seoul')).strftime("%m/%d/%H/%M")

tokenizer = AutoTokenizer.from_pretrained("digit82/kobart-summarization")
model_name = "digit82/kobart-summarization"

user_name = 'JHI'
team_name ='byte_busters'
project_name = f'NLP_{user_name}'

origin_path = "/data/ephemeral/home/baseline"
data_path = f'/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data'
output_path = f'{origin_path}/output'
log_path = f'{origin_path}/log'
pred_path = f'{origin_path}/results'
chk_path = f'{origin_path}/model'

os.makedirs(data_path, exist_ok=True)
os.makedirs(output_path, exist_ok=True)
os.makedirs(log_path, exist_ok=True)
os.makedirs(pred_path, exist_ok=True)
os.makedirs(chk_path, exist_ok=True)

config_data = {
    "general": {
        "data_path": data_path,             # 데이터 경로 지정
        "output_dir": output_path,          # 모델 최종 출력 값 저장 경로 지정
        "model_name": model_name            # 모델 이름 지정
    },
    "tokenizer": {
        "encoder_max_len": 512,                                     # 인코더 최대 길이 지정. 초과 토큰은 잘라내거나 패딩 처리
        "decoder_max_len": 100,                                     # 디코더 최대 길이 지정
        "bos_token": f"{tokenizer.bos_token}",                      # 시작 토큰 지정
        "eos_token": f"{tokenizer.eos_token}",                      # 종료 토큰 지정
        # 특정 단어들이 분해되어 tokenization이 수행되지 않도록 special_tokens을 지정해줍니다.
        "special_tokens": ['#Address#', '#CarNumber#', '#CardNumber#', '#DateOfBirth#', '#Email#', '#PassportNumber#', '#Person1#', '#Person2#', '#Person3#', '#Person4#', '#Person5#', '#Person6#', '#Person7#', '#PhoneNumber#', '#SSN#']
    },
    "training": {
        # 학습 처리 관련 설정
        "overwrite_output_dir": True,                                # 출력 디렉토리 덮어쓰기 여부 지정     
        "seed": 42,                                                  # 랜덤 시드 지정
        "num_train_epochs": 7,                                      # 학습 에폭 수 지정
        "per_device_train_batch_size": 16,                           # 학습 배치 크기 지정
        "per_device_eval_batch_size": 32,                            # 평가 배치 크기 지정
        


        # 학습률, 스케줄러 관련 설정
        "learning_rate": 1.9975648372331855e-05,                                       # 학습률 지정
        "warmup_ratio": 0.1,                                         # 스케줄러 초기 학습률 지정. 학습 초기 학습률을 선형적으로 증가하도록 비율 지정
        "weight_decay": 0.014830445951769348,                                        # 가중치 감쇠 지정. 학습 중 가중치를 줄이는 기법으로, 과적합을 방지하는 데 도움
        "lr_scheduler_type": 'cosine',                               # 학습률 스케줄러 유형 지정
        "optim": 'adamw_torch',                                      # 최적화 알고리즘 지정
        "gradient_accumulation_steps": 2,                            # 그래디언트 누적 스텝 지정. GPU 메모리 부족 시 사용
        "early_stopping_patience": 3,                               # 조기 중단 패턴 지정. 평가 지표가 개선되지 않은 경우 중단
        "early_stopping_threshold": 0.001,                          # 조기 중단 임계값 지정
        
        # 평가 및 모델 저장 관련 설정
        "evaluation_strategy": 'epoch',                              # 평가 기준 지정
        "save_strategy": 'no',                                    # 모델 가중치 저장 기준 지정
        "save_total_limit": None,                                       # 학습 중 저장할 모델 수 지정
        "greater_is_better": True,                                  # 모델 성능 평가 지표 지정
        "load_best_model_at_end": False,                              # 최적 모델 마지막에 로드 여부 지정
        "fp16": True,                                                # 16비트 부동 소수점 사용 여부 지정
        
        # 로깅 관련 설정
        "logging_dir": log_path,                                    # 로깅 디렉토리 지정
        "logging_strategy": "epoch",                                # 로깅 기준  지정
        "logging_steps": 1,                                         # 로깅 스텝 지정
        "report_to": "none",                                        # wandb 사용 여부 지정
        
        # 예측 관련 설정
        "predict_with_generate": True,                              # 평가 시 디코더 출력 생성 여부 지정
        "metric_for_best_model": "combined_score",                  # 최적 모델 평가 지표 지정 (combined_score는 rouge-1, rouge-2, rouge-l의 F-1 score를 평균한 값 *100)
        "generation_max_length": 100,                               # 평가 시 생성할 최대 길이 지정
        "generation_num_beams": 4,
        "no_repeat_ngram_size": 2,
        "length_penalty": 1.0,
        "repetition_penalty": 1.0,
        
        "do_train": True,                                           # 학습 여부 지정
        "do_eval": True,                                            # 평가 여부 지정
        "label_smoothing_factor": 0.1,                              # 라벨 스무딩 지정
        "max_grad_norm": 1.0,                                        # 그래디언트 클리핑 지정

        "num_workers": 4,                                               # num_workers 추가
        "pin_memory": True                                            # pin_memory 추가
    },

    "evaluation": {
        "generation_params": {
            "num_beams": 4,
            "no_repeat_ngram_size": 2,
            "length_penalty": 1.0,
            "max_length": 150,
            "min_length": 20,
            "repetition_penalty": 1.0
        }
    },

    # (선택) wandb 홈페이지에 가입하여 얻은 정보를 기반으로 작성합니다.
    "wandb": {
        "entity": team_name,                        # wandb 엔티티 이름 지정
        "project": project_name,                    # wandb 프로젝트 이름 지정
        "name": f"{user_name}_{model_name}_{curr_time}"                                 # wandb run 이름 지정
    },
    "inference": {
        "ckt_path": chk_path,   # 모델의 checkpoint와 best model 저장 경로 설정
        "checkpoint_step": None,                                        # 나중에 모델 로드할 때를 위해 checkpoint 파라미터 설정 (None은 최종 모델을 로드하는 것을 의미)
        "result_path": pred_path,                                 # 예측 결과 저장 경로 설정
        "no_repeat_ngram_size": 2,                                      # 중복 생성 방지 위한 n-gram 크기 설정
        "early_stopping": True,                                         # 조기 중단 여부 지정
        "generate_max_length": 100,                                     # 생성 최대 길이 지정
        "num_beams": 6,                                                 # 빔 서치에서 생성할 빔 수 지정
        "batch_size" : 32,                                              # 평가 시 사용할 배치 크기 지정
        "length_penalty": 1.0,
        "repetition_penalty": 1.0,
        # 정확한 모델 평가를 위해 제거할 불필요한 생성 토큰들을 정의합니다.
        "remove_tokens": ['<usr>', f"{tokenizer.bos_token}", f"{tokenizer.eos_token}", f"{tokenizer.pad_token}"]
    },
    "bart_config": {
        "dropout": 0.2,
        "attention_dropout": 0.1,
        "activation_dropout": 0.1,
        "classifier_dropout": 0.1,
        "length_penalty": 1.0,
        "repetition_penalty": 1.0,
        "no_repeat_ngram_size": 2
    }
}

print('config 생성 중')
config_path = "./config.yaml"
with open(config_path, "w") as file:
    yaml.dump(config_data, file, allow_unicode=True)

    
print('config 생성 완료')