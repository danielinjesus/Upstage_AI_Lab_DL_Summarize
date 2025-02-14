# 기본 라이브러리
import pandas as pd
import os
import re
import json
from tqdm import tqdm

# 시간 관련 라이브러리
from datetime import datetime
import pytz

# 파일 관련 라이브러리
import yaml 
import shutil
from glob import glob
from pprint import pprint
from itertools import product
# 모델 관련 라이브러리
import torch
import pytorch_lightning as pl
from rouge import Rouge # 모델의 성능을 평가하기 위한 라이브러리입니다.

from torch.utils.data import Dataset , DataLoader
from transformers import AutoTokenizer, BartForConditionalGeneration, BartConfig
from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer
from transformers import Trainer, TrainingArguments
from transformers import EarlyStoppingCallback

# wandb 라이브러리
import wandb # 모델 학습 과정을 손쉽게 Tracking하고, 시각화할 수 있는 라이브러리입니다.
korea_time = datetime.now(pytz.timezone('Asia/Seoul'))
kr_time = korea_time.strftime("%m%d_%H%M")

from torch.serialization import add_safe_globals

# from sklearn.model_selection import KFold


########################################################
# 기본 설정
########################################################

tokenizer = AutoTokenizer.from_pretrained("digit82/kobart-summarization")
model_name = "digit82/kobart-summarization"




########################################################
# config 설정
########################################################

config_data = {
    "general": {
        "data_path": "/data/ephemeral/home/baseline/data",          # 데이터 경로 지정
        "output_dir": "/data/ephemeral/home/NLP_JES/output",        # 모델 최종 출력 값 저장 경로 지정
        "model_name": model_name,                                   # 모델 이름 지정
        "run_time": kr_time                                         # 실행 시간 지정
    },
    "tokenizer": {
        "encoder_max_len": 512,                                     # 인코더 최대 길이 지정. 초과 토큰은 잘라내거나 패딩 처리
        "decoder_max_len": 100,                                     # 디코더 최대 길이 지정
        "bos_token": f"{tokenizer.bos_token}",                      # 시작 토큰 지정
        "eos_token": f"{tokenizer.eos_token}",                      # 종료 토큰 지정
        # 특정 단어들이 분해되어 tokenization이 수행되지 않도록 special_tokens을 지정해줍니다.
        "special_tokens": ['#Person1#', '#Person2#', '#Person3#', '#Person4#', '#Person5#', '#Person6#', '#Person7#', '#PhoneNumber#', '#Address#', '#PassportNumber#']
    },
    "training": {
        # 학습 처리 관련 설정
        "overwrite_output_dir": True,                                # 출력 디렉토리 덮어쓰기 여부 지정     
        "seed": 42,                                                  # 랜덤 시드 지정
        "num_train_epochs": 10,                                      # 학습 에폭 수 지정
        "per_device_train_batch_size": 50,                           # 학습 배치 크기 지정
        "per_device_eval_batch_size": 32,                            # 평가 배치 크기 지정
        


        # 학습률, 스케줄러 관련 설정
        "learning_rate": 1e-5,                                       # 학습률 지정
        "warmup_ratio": 0.1,                                         # 스케줄러 초기 학습률 지정. 학습 초기 학습률을 선형적으로 증가하도록 비율 지정
        "weight_decay": 0.01,                                        # 가중치 감쇠 지정. 학습 중 가중치를 줄이는 기법으로, 과적합을 방지하는 데 도움
        "lr_scheduler_type": 'cosine',                               # 학습률 스케줄러 유형 지정
        "optim": 'adamw_torch',                                      # 최적화 알고리즘 지정
        "gradient_accumulation_steps": 1,                            # 그래디언트 누적 스텝 지정. GPU 메모리 부족 시 사용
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
        "logging_dir": "./logs",                                    # 로깅 디렉토리 지정
        "logging_strategy": "epoch",                                # 로깅 기준  지정
        "logging_steps": 1,                                         # 로깅 스텝 지정
        "report_to": "wandb",                                        # wandb 사용 여부 지정
        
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
        "entity": "byte_busters",                        # wandb 엔티티 이름 지정
        "project": "NLP-JES",                            # wandb 프로젝트 이름 지정
        "name": f"JES_{model_name}_{kr_time}"            # wandb run 이름 지정
    },
    "inference": {
        "ckt_path": "/data/ephemeral/home/NLP_JES/output/best_model",   # 모델의 checkpoint와 best model 저장 경로 설정
        "checkpoint_step": None,                                        # 나중에 모델 로드할 때를 위해 checkpoint 파라미터 설정 (None은 최종 모델을 로드하는 것을 의미)
        "result_path": "./prediction/",                                 # 예측 결과 저장 경로 설정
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

# config 저장 및 불러오기 
config_path = "./config.yaml"
with open(config_path, "w") as file:
    yaml.dump(config_data, file, allow_unicode=True)
with open(config_path, "r") as file:
    loaded_config = yaml.safe_load(file)


########################################################
# 데이터 가공 클래스 정의
########################################################
# 데이터 전처리를 위한 클래스로, 데이터셋을 데이터프레임으로 변환하고 인코더와 디코더의 입력을 생성합니다.
class Preprocess:
    def __init__(self,                  # 클래스 초기화 함수
            bos_token: str,             
            eos_token: str,             
            config: dict
        ) -> None:

        self.bos_token = bos_token      # 시작 토큰 지정
        self.eos_token = eos_token      # 종료 토큰 지정
        # Store special tokens to preserve
        self.special_tokens = config['tokenizer']['special_tokens']
        
        self.cleaners = [
            self.remove_multiple_spaces,
            self.normalize_whitespace,
            self.clean_special_chars
        ]
    
    def remove_multiple_spaces(self, text):
        return ' '.join(text.split())
    
    def normalize_whitespace(self, text):
        return re.sub(r'[\s\xa0\u3000]+', ' ', text)
    
    def clean_special_chars(self, text):
        # 스페셜 토큰을 식별하고 보호하기 위해 고유한 자리 표시자로 바꿉니다.
        protected_tokens = {}
        for idx, token in enumerate(self.special_tokens):
            # 청소에 영향을 받지 않는 고유한 자리 표시자를 만듭니다.
            placeholder = f"__PROTECTED_TOKEN_{idx}__"
            # 토큰의 모든 변형을 찾습니다. (해시태그가 있거나 없거나)
            base_token = token.replace('#', '')
            # Person1, Person2 등을 찾습니다. 해시태그가 있거나 없거나
            pattern = f"(?:#{base_token}#|{base_token})"
            text = re.sub(pattern, placeholder, text)
            protected_tokens[placeholder] = token

        # 남은 텍스트를 청소합니다.
        cleaned_text = re.sub(r'[^가-힣a-zA-Z0-9.,!?\'\s]', ' ', text)
        cleaned_text = ' '.join(cleaned_text.split())  # Remove extra whitespace

        # 보호된 토큰을 복원합니다.
        for placeholder, token in protected_tokens.items():
            cleaned_text = cleaned_text.replace(placeholder, token)
        
        return cleaned_text
    
    def clean_text(self, text):
        for cleaner in self.cleaners:
            text = cleaner(text)
        return text
    
    @staticmethod                    # 데이터셋 파일을 데이터프레임으로 변환하는 함수
    # 실험에 필요한 컬럼을 가져옵니다.
    def make_set_as_df(file_path, is_train = True):
        if is_train:
            df = pd.read_csv(file_path)
            train_df = df[['fname','dialogue','summary']]
            return train_df
        else:
            df = pd.read_csv(file_path)
            test_df = df[['fname','dialogue']]
            return test_df

    # BART 모델의 입력, 출력 형태를 맞추기 위해 전처리를 진행합니다.
    def make_input(self, dataset, is_test = False):
        if is_test:
            encoder_input = dataset['dialogue'].apply(self.clean_text)      # 텍스트 정제 
            decoder_input = [self.bos_token] * len(dataset['dialogue'])
            return encoder_input.tolist(), list(decoder_input)
        else:
            encoder_input = dataset['dialogue'].apply(self.clean_text)   # 텍스트 정제 
            decoder_input = dataset['summary'].apply(lambda x: self.bos_token + self.clean_text(str(x))) # 텍스트 정제 후 시작 토큰 추가
            decoder_output = dataset['summary'].apply(lambda x: self.clean_text(str(x)) + self.eos_token) # 텍스트 정제 후 종료 토큰 추가
            return encoder_input.tolist(), decoder_input.tolist(), decoder_output.tolist()

########################################################
# 데이터셋 생성 클래스 정의
########################################################
# Train에 사용되는 Dataset 클래스를 정의합니다.
class DatasetForTrain(Dataset):
    def __init__(self, encoder_input, decoder_input, labels, len):      # 데이터셋 클래스 초기화 함수
        self.encoder_input = encoder_input                              # 인코더 입력
        self.decoder_input = decoder_input                              # 디코더 입력
        self.labels = labels                                            # 디코더 출력
        self.len = len                                                  # 데이터셋 길이
    
    # 인코더(item)와 디코더(item2)를 처리 후 하나의 딕셔너리 데이터로 합치고 라벨 추가
    def __getitem__(self, idx):        
        item = {key: val[idx].clone().detach() for key, val in self.encoder_input.items()} # item[input_ids], item[attention_mask]
        item2 = {key: val[idx].clone().detach() for key, val in self.decoder_input.items()} # item2[input_ids], item2[attention_mask]
        item2['decoder_input_ids'] = item2['input_ids']             # item2: 디코더 입력 데이터
        item2['decoder_attention_mask'] = item2['attention_mask']   
        item2.pop('input_ids')              # 디코더 입력 데이터에서 input_ids 제거
        item2.pop('attention_mask')         # 디코더 입력 데이터에서 attention_mask 제거
        item.update(item2)                                              #item[input_ids], item[attention_mask] item[decoder_input_ids], item[decoder_attention_mask]
        item['labels'] = self.labels['input_ids'][idx]                  #item[input_ids], item[attention_mask] item[decoder_input_ids], item[decoder_attention_mask], item[labels]
        return item

    def __len__(self):
        return self.len

# Validation에 사용되는 Dataset 클래스를 정의합니다.
class DatasetForVal(Dataset):
    def __init__(self, encoder_input, decoder_input, labels, len):
        self.encoder_input = encoder_input
        self.decoder_input = decoder_input
        self.labels = labels
        self.len = len

    def __getitem__(self, idx):
        item = {key: val[idx].clone().detach() for key, val in self.encoder_input.items()} # item[input_ids], item[attention_mask]
        item2 = {key: val[idx].clone().detach() for key, val in self.decoder_input.items()} # item2[input_ids], item2[attention_mask]
        item2['decoder_input_ids'] = item2['input_ids']
        item2['decoder_attention_mask'] = item2['attention_mask']
        item2.pop('input_ids')
        item2.pop('attention_mask')
        item.update(item2) #item[input_ids], item[attention_mask] item[decoder_input_ids], item[decoder_attention_mask]
        item['labels'] = self.labels['input_ids'][idx] #item[input_ids], item[attention_mask] item[decoder_input_ids], item[decoder_attention_mask], item[labels]
        return item

    def __len__(self):
        return self.len

# Test에 사용되는 Dataset 클래스를 정의합니다. 디코더 없이 인코더만 사용하고 각 샘플을 테스트 ID와 함께 출력
class DatasetForInference(Dataset):
    def __init__(self, encoder_input, test_id, len):
        self.encoder_input = encoder_input
        self.test_id = test_id
        self.len = len

    def __getitem__(self, idx):
        item = {key: val[idx].clone().detach() for key, val in self.encoder_input.items()}
        item['ID'] = self.test_id[idx]
        return item

    def __len__(self):
        return self.len


########################################################
# 데이터셋 만들기
########################################################
# tokenization 과정까지 진행된 최종적으로 모델에 입력될 데이터를 출력합니다.
@torch.no_grad() # 그래디언트 계산을 하지 않도록 설정
def prepare_train_dataset(config, preprocessor, data_path, tokenizer):
    cache_dir = os.path.join(data_path, 'cache')  # 캐시 디렉토리 경로 설정
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, 'tokenized_data.pt')
    
    if os.path.exists(cache_file):
        print("Loading cached tokenized data...")
        cached_data = torch.load(cache_file)
        return cached_data['train'], cached_data['val']
    
    train_file_path = os.path.join(data_path,'train.csv')
    val_file_path = os.path.join(data_path,'dev.csv')

    # train, validation에 대해 각각 데이터프레임을 구축합니다.
    train_data = preprocessor.make_set_as_df(train_file_path)
    val_data = preprocessor.make_set_as_df(val_file_path)

    print('-'*150)
    print(f'train_data:\n {train_data["dialogue"][0]}')
    print(f'train_label:\n {train_data["summary"][0]}')

    print('-'*150)
    print(f'val_data:\n {val_data["dialogue"][0]}')
    print(f'val_label:\n {val_data["summary"][0]}')

    # 인코더와 디코더의 입력/출력 형태를 맞추기 위해 전처리 함수를 통해 데이터를 가공합니다.
    '''
    인코더 입력: 대화 내용
    디코더 입력: 시작 토큰 + 요약 내용
    디코더 출력: 요약 내용 + 종료 토큰
    '''
    encoder_input_train , decoder_input_train, decoder_output_train = preprocessor.make_input(train_data)
    encoder_input_val , decoder_input_val, decoder_output_val = preprocessor.make_input(val_data)
    print('-'*10, 'Load data complete', '-'*10,)

    # 모델에 입력될 데이터를 토큰화 합니다.
    tokenized_encoder_inputs = tokenizer(
        encoder_input_train,                                    # 인코더 입력 데이터
        return_tensors="pt",                                    # 토큰화 결과를 텐서로 반환(pt: pytorch)
        padding=True,                                           # 패딩 여부 지정
        add_special_tokens=True,                                # 특수 토큰 추가 여부 지정
        truncation=True,                                        # 문장 자르기 여부 지정(True: 문장 자르기, False: 문장 자르지 않기) 기준은 max_length
        max_length=config['tokenizer']['encoder_max_len'],      # 최대 토큰 길이 지정
        return_token_type_ids=False)                            # 토큰 타입 아이디 반환 여부 지정
    tokenized_decoder_inputs = tokenizer(
        decoder_input_train, 
        return_tensors="pt", 
        padding=True,
        add_special_tokens=True, 
        truncation=True, 
        max_length=config['tokenizer']['decoder_max_len'], 
        return_token_type_ids=False)
    tokenized_decoder_ouputs = tokenizer(
        decoder_output_train, 
        return_tensors="pt", 
        padding=True, 
        add_special_tokens=True, 
        truncation=True, 
        max_length=config['tokenizer']['decoder_max_len'], 
        return_token_type_ids=False)

    # 토큰화된 데이터를 모델에 입력할 수 있도록 데이터셋 클래스를 정의합니다.
    train_inputs_dataset = DatasetForTrain(
        tokenized_encoder_inputs, 
        tokenized_decoder_inputs, 
        tokenized_decoder_ouputs,
        len(encoder_input_train))



    val_tokenized_encoder_inputs = tokenizer(
        encoder_input_val, 
        return_tensors="pt", 
        padding=True, 
        add_special_tokens=True, 
        truncation=True, 
        max_length=config['tokenizer']['encoder_max_len'], 
        return_token_type_ids=False)
    val_tokenized_decoder_inputs = tokenizer(
        decoder_input_val, 
        return_tensors="pt", 
        padding=True, 
        add_special_tokens=True, 
        truncation=True, 
        max_length=config['tokenizer']['decoder_max_len'], 
        return_token_type_ids=False)
    val_tokenized_decoder_ouputs = tokenizer(
        decoder_output_val, 
        return_tensors="pt", 
        padding=True, 
        add_special_tokens=True, 
        truncation=True, 
        max_length=config['tokenizer']['decoder_max_len'], 
        return_token_type_ids=False)

    val_inputs_dataset = DatasetForVal(
        val_tokenized_encoder_inputs, 
        val_tokenized_decoder_inputs, 
        val_tokenized_decoder_ouputs,
        len(encoder_input_val))

    print('-'*10, 'Make dataset complete', '-'*10,)
    
    # Cache the results
    torch.save({
        'train': train_inputs_dataset,
        'val': val_inputs_dataset
    }, cache_file)
    
    return train_inputs_dataset, val_inputs_dataset


########################################################
# 모델 성능 평가 함수
########################################################

# 모델 성능에 대한 평가 지표를 정의합니다. 본 대회에서는 ROUGE 점수를 통해 모델의 성능을 평가합니다.
def compute_metrics(config, tokenizer, pred):
    rouge = Rouge()
    
    predictions = pred.predictions
    if isinstance(predictions, tuple):
        predictions = predictions[0]  
    
    labels = pred.label_ids
    labels[labels == -100] = tokenizer.pad_token_id
    predictions[predictions == -100] = tokenizer.pad_token_id

    # First decode without skipping any tokens
    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=False)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=False)

    # 정확한 평가를 위해 미리 정의된 불필요한 생성토큰들을 제거합니다.
    replaced_predictions = decoded_preds.copy()
    replaced_labels = decoded_labels.copy()  # labels.copy()에서 변경

    # 1. First normalize special tokens - they should be preserved exactly as defined
    special_tokens = config['tokenizer']['special_tokens']
    special_token_patterns = {}
    
    # Define common mistaken prefixes for Person tokens
    person_prefixes = ['P', 'Pon', 'Ponon', 'Performance', 'person', 'PERSON', 'Per']
    
    for token in special_tokens:
        base_token = token.replace('#', '')
        patterns = []
        
        if base_token.startswith('Person'):
            person_number = base_token[-1]
            # Add all possible person token variations
            for prefix in person_prefixes:
                patterns.extend([
                    f"{prefix}{person_number}",
                    f"{prefix} {person_number}",
                    f"{prefix}{base_token}",
                    f"{prefix} {base_token}"
                ])
            
        # Add general patterns for all special tokens
        patterns.extend([
            f"#{base_token}#",
            base_token,
            f"# {base_token} #",
            f"#{base_token} #",
            f"# {base_token}#",
            f"#{base_token}"
        ])
        
        # Remove None values and duplicates
        patterns = list(set([p for p in patterns if p is not None]))
        special_token_patterns[token] = '|'.join(patterns)

    # 2. Temporarily replace special tokens with unique placeholders
    placeholders = {}
    for i, (token, pattern) in enumerate(special_token_patterns.items()):
        placeholder = f"__PLACEHOLDER_{i}__"
        placeholders[placeholder] = token
        
        # First, handle exact matches of incorrect variations
        for prefix in person_prefixes:
            if 'Person' in token:
                person_number = token.replace('#', '').replace('Person', '')
                replaced_predictions = [sent.replace(f"{prefix}{person_number}", placeholder) for sent in replaced_predictions]
                replaced_labels = [sent.replace(f"{prefix}{person_number}", placeholder) for sent in replaced_labels]
        
        # Then use regex for more complex patterns
        replaced_predictions = [re.sub(f"\\b({pattern})\\b", placeholder, sent, flags=re.IGNORECASE) for sent in replaced_predictions]
        replaced_labels = [re.sub(f"\\b({pattern})\\b", placeholder, sent, flags=re.IGNORECASE) for sent in replaced_labels]

    # 3. Clean the text (remove unwanted tokens and normalize spacing)
    remove_tokens = config['inference']['remove_tokens']
    for token in remove_tokens:
        replaced_predictions = [sentence.replace(token, " ") for sentence in replaced_predictions]
        replaced_labels = [sentence.replace(token, " ") for sentence in replaced_labels]

    # 4. Normalize whitespace
    replaced_predictions = [' '.join(sent.split()) for sent in replaced_predictions]
    replaced_labels = [' '.join(sent.split()) for sent in replaced_labels]

    # 5. Restore special tokens from placeholders
    for placeholder, token in placeholders.items():
        replaced_predictions = [sent.replace(placeholder, token) for sent in replaced_predictions]
        replaced_labels = [sent.replace(placeholder, token) for sent in replaced_labels]

    # Debug output
    print('-'*150)
    for i in range(min(3, len(replaced_predictions))):
        print(f"PRED: {replaced_predictions[i]}")
        print(f"GOLD: {replaced_labels[i]}")
        print('-'*150)

    # 최종적인 ROUGE 점수를 계산합니다.
    results = rouge.get_scores(replaced_predictions, replaced_labels, avg=True)
    combined_score = ((results['rouge-1']['f'] + results['rouge-2']['f'] + results['rouge-l']['f']) / 3) * 100

    # ROUGE 점수 중 F-1 score를 통해 평가합니다.
    # result = {key: value["f"] for key, value in results.items()}
    result = {
        'combined_score': combined_score,
        'rouge-1': results['rouge-1']['f'],
        'rouge-2': results['rouge-2']['f'],
        'rouge-l': results['rouge-l']['f'],
        'rouge-1-precision': results['rouge-1']['p'],
        'rouge-1-recall': results['rouge-1']['r'],
        'rouge-2-precision': results['rouge-2']['p'],
        'rouge-2-recall': results['rouge-2']['r'],
        'rouge-l-precision': results['rouge-l']['p'],
        'rouge-l-recall': results['rouge-l']['r']
        # METEOR, BLEU, exact match, semantic similarity metrics 추가 고려
    }
    return result


# 학습을 위한 trainer 클래스와 매개변수를 정의합니다.
def load_trainer_for_train(config, generate_model, tokenizer, train_inputs_dataset, val_inputs_dataset):
    print('-'*10, 'Make training arguments', '-'*10,)
    # set training args
    training_args = Seq2SeqTrainingArguments(
                # 기본 설정
                output_dir=config['general']['output_dir'],                                     
                overwrite_output_dir=config['training']['overwrite_output_dir'],
                seed=config['training']['seed'],
                num_train_epochs=config['training']['num_train_epochs'],                        
                per_device_train_batch_size=config['training']['per_device_train_batch_size'],  
                per_device_eval_batch_size=config['training']['per_device_eval_batch_size'],    
                
                # 학습률, 스케줄러 관련 설정
                learning_rate=config['training']['learning_rate'],                              
                warmup_ratio=config['training']['warmup_ratio'],                                
                weight_decay=config['training']['weight_decay'],                                
                lr_scheduler_type=config['training']['lr_scheduler_type'],
                optim =config['training']['optim'],
                gradient_accumulation_steps=config['training']['gradient_accumulation_steps'],  # gradient accumulation steps는 모델 학습 시 사용되는 파라미터
                # early_stopping_patience=config['training']['early_stopping_patience'],
                # early_stopping_threshold=config['training']['early_stopping_threshold'],
                
                # 평가 및 모델 저장 관련 설정
                evaluation_strategy=config['training']['evaluation_strategy'],          
                save_strategy=config['training']['save_strategy'],
                save_total_limit=config['training']['save_total_limit'],                
                greater_is_better=config['training']['greater_is_better'],                    
                load_best_model_at_end=config['training']['load_best_model_at_end'],    
                fp16=config['training']['fp16'],    
                
                # 로깅 관련 설정
                logging_dir=config['training']['logging_dir'],              
                logging_strategy=config['training']['logging_strategy'],
                logging_steps=config['training']['logging_steps'],
                report_to=config['training']['report_to'],
                
                # 예측 관련 설정
                predict_with_generate=config['training']['predict_with_generate'],      
                metric_for_best_model=config['training']['metric_for_best_model'],          
                generation_max_length=config['training']['generation_max_length'],
                # generation_num_beams=config['training']['generation_num_beams'],
                # no_repeat_ngram_size=config['training']['no_repeat_ngram_size'],
                # length_penalty=config['training']['length_penalty'],
                # repetition_penalty=config['training']['repetition_penalty'],

                
                # 기타 설정
                do_train=config['training']['do_train'],
                do_eval=config['training']['do_eval'],
                label_smoothing_factor=config['training']['label_smoothing_factor'],
                max_grad_norm=config['training']['max_grad_norm'],

                # dataloader 설정
                dataloader_num_workers=config['training']['num_workers'],      # num_workers 추가
                dataloader_pin_memory=config['training']['pin_memory']        # pin_memory 추가
            )

    # # (선택) 모델의 학습 과정을 추적하는 wandb를 사용하기 위해 초기화 해줍니다.
    wandb.init(
        entity=config['wandb']['entity'],
        project=config['wandb']['project'],
        name=config['wandb']['name'],
        settings=wandb.Settings(start_method="thread"),
        config=config  # Add this to log the configuration
    )

    # return compute_metrics(config, tokenizer, pred, 
    #                        no_repeat_ngram_size=config['training']['no_repeat_ngram_size'], 
    #                        length_penalty=config['training']['length_penalty'], 
    #                        repetition_penalty=config['training']['repetition_penalty'])
    
    
    # 커스텀 trainer 클래스를 정의합니다.
    class CustomSeq2SeqTrainer(Seq2SeqTrainer):
        def __init__(self, config, *args, **kwargs):
            self.config = config
            super().__init__(*args, **kwargs)
        
        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
            if prediction_loss_only:
                return super().prediction_step(
                    model, inputs, prediction_loss_only=prediction_loss_only, ignore_keys=ignore_keys
                )

            has_labels = "labels" in inputs
            inputs = self._prepare_inputs(inputs)

            # Convert and verify input tensors
            input_ids = inputs["input_ids"].to(model.device, dtype=torch.long)
            attention_mask = inputs["attention_mask"].to(model.device, dtype=torch.long)

            # Add special token forcing logic
            def force_special_tokens(batch_ids):
                outputs = []
                for ids in batch_ids:
                    text = self.tokenizer.decode(ids, skip_special_tokens=False)
                    # Force correct special token format using regex
                    for token in self.config['tokenizer']['special_tokens']:
                        base = token.replace('#', '')
                        pattern = f'(?:P|Pon|Ponon|Performance|Perserson|person|PERSON|Per){base[-1]}|{base}'
                        text = re.sub(pattern, token, text)
                    new_ids = self.tokenizer.encode(text, add_special_tokens=False)
                    outputs.append(new_ids)
                return outputs

            # Evaluation 시에만 사용할 generation parameters
            gen_kwargs = {
                "max_length": self.config['evaluation']['generation_params']['max_length'],
                "min_length": self.config['evaluation']['generation_params']['min_length'],
                "num_beams": self.config['evaluation']['generation_params']['num_beams'],
                "no_repeat_ngram_size": self.config['evaluation']['generation_params']['no_repeat_ngram_size'],
                "length_penalty": self.config['evaluation']['generation_params']['length_penalty'],
                "repetition_penalty": self.config['evaluation']['generation_params']['repetition_penalty'],
                "pad_token_id": model.config.pad_token_id,
                "eos_token_id": model.config.eos_token_id,
                "prefix_allowed_tokens_fn": lambda batch_id, sent: force_special_tokens(sent)  # Add special token forcing
            }

            # Generate with error handling
            with torch.no_grad():
                try:
                    generated_tokens = model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        **gen_kwargs
                    )
                except RuntimeError as e:
                    if "out of memory" in str(e):
                        print("CUDA out of memory. Attempting to recover...")
                        if hasattr(torch.cuda, 'empty_cache'):
                            torch.cuda.empty_cache()
                        # Try again with reduced parameters
                        gen_kwargs["max_length"] = min(64, gen_kwargs["max_length"])
                        gen_kwargs["num_beams"] = 1
                        generated_tokens = model.generate(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            **gen_kwargs
                        )
                    else:
                        raise e

            if has_labels:
                labels = inputs["labels"].to(model.device, dtype=torch.long)
            else:
                labels = None

            return (None, generated_tokens, labels)
    
    # Trainer 클래스를 정의합니다.
    # trainer = Seq2SeqTrainer(
    trainer = CustomSeq2SeqTrainer(
        config=config,  # config를 첫 번째 인자로 전달
        model=generate_model,
        args=training_args,
        train_dataset=train_inputs_dataset,
        eval_dataset=val_inputs_dataset,
        tokenizer=tokenizer,
        compute_metrics=lambda pred: compute_metrics(config, tokenizer, pred)
    )
    print('-'*10, 'Make trainer complete', '-'*10,)

    return trainer

# 학습을 위한 tokenizer와 사전 학습된 모델을 불러옵니다.
def load_tokenizer_and_model_for_train(config, device):
    print('-'*10, 'Load tokenizer & model', '-'*10,)
    model_name = config['general']['model_name']
    bart_config = BartConfig().from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Add special tokens and ensure they're treated as single tokens
    special_tokens_dict = {
        'additional_special_tokens': config['tokenizer']['special_tokens']
    }
    num_added_toks = tokenizer.add_special_tokens(special_tokens_dict)
    print(f"Added {num_added_toks} special tokens")

    # Ensure special tokens are never split
    tokenizer.never_split = set(config['tokenizer']['special_tokens'])
    
    # Add special token patterns to the tokenizer for generation
    special_token_re = '|'.join(map(re.escape, config['tokenizer']['special_tokens']))
    tokenizer.special_token_pattern = re.compile(f'({special_token_re})')

    generate_model = BartForConditionalGeneration.from_pretrained(
        config['general']['model_name'],
        config=bart_config
    )

    # Resize token embeddings to account for new special tokens
    generate_model.resize_token_embeddings(len(tokenizer))
    
    # Add special token handling to the model's generation config
    generate_model.config.no_split_token_list = config['tokenizer']['special_tokens']
    
    generate_model.to(device)
    return generate_model, tokenizer



########################################################
# 모델 학습 함수 (+ cache 정리)
########################################################

def clean_cuda_cache():
    """CUDA 캐시를 정리하여 OOM 오류를 방지합니다."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        import gc
        gc.collect()
        print("CUDA cache cleaned")

def clean_resources():
    """리소스를 정리합니다."""
    clean_cuda_cache()
    wandb.finish()
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()

def validate_config_types(config):
    """config 파라미터를 올바른 타입으로 검증하고 변환합니다."""
    training = config['training']
    
    # Integer parameters
    int_params = ['per_device_train_batch_size', 'per_device_eval_batch_size', 
                 'generation_max_length', 'generation_num_beams', 'logging_steps']
    for param in int_params:
        if param in training:
            training[param] = int(training[param])
    
    # Float parameters
    float_params = ['learning_rate', 'warmup_ratio', 'weight_decay', 
                   'length_penalty', 'repetition_penalty']
    for param in float_params:
        if param in training:
            training[param] = float(training[param])
    
    return config

def main(config, param_combination=None):
    try:
        if param_combination:
            # Update training parameters
            for key, value in param_combination['training'].items():
                config['training'][key] = value
            
            # Update evaluation parameters
            config['evaluation']['generation_params'].update(
                param_combination['evaluation']['generation_params']
            )

            # Update wandb name
            config['wandb']['name'] = f"{kr_time}_JES_{config['general']['model_name']}_" + \
                                    f"lr{param_combination['training']['learning_rate']}_" + \
                                    f"beam{param_combination['evaluation']['generation_params']['num_beams']}"

        # 사용할 device를 정의합니다.
        device = torch.device('cuda:0' if torch.cuda.is_available()  else 'cpu')
        print('-'*10, f'device : {device}', '-'*10,)
        print(torch.__version__)

        # 사용할 모델과 tokenizer를 불러옵니다.
        generate_model, tokenizer = load_tokenizer_and_model_for_train(config,device)
        print('-'*10,"tokenizer special tokens : ",tokenizer.special_tokens_map,'-'*10)

        # 학습에 사용할 데이터셋을 불러옵니다.
        preprocessor = Preprocess(
            config['tokenizer']['bos_token'], 
            config['tokenizer']['eos_token'],
            config  # Add config parameter
        )
        data_path = config['general']['data_path']
        train_inputs_dataset, val_inputs_dataset = prepare_train_dataset(config,preprocessor, data_path, tokenizer)

        # Trainer 클래스를 불러옵니다.
        trainer = load_trainer_for_train(config, generate_model,tokenizer,train_inputs_dataset,val_inputs_dataset)
        
        train_result = trainer.train()
        
        # Log final metrics
        final_metrics = {
            'train_metrics': train_result.metrics,
            'eval_metrics': trainer.evaluate()
        }
        

        wandb.log(final_metrics)
        return final_metrics
    
    except Exception as e:
        print(f"Training failed: {str(e)}")
        raise
    finally:
        clean_resources()

def run_parameter_optimization(config):
    experiment_dir = os.path.join(config['general']['output_dir'], 'parameter_optimization')
    os.makedirs(experiment_dir, exist_ok=True)
    
   
    param_combinations = generate_parameter_combinations()
    
    best_metrics = []
    for i, params in enumerate(param_combinations):
        print(f"\nRunning experiment {i+1}/{len(param_combinations)}")
        print(f"Parameters: {params}")
        
        try:
            # # Run training with current parameter combination
            # best_metric = main(config.copy(), params)
            metrics = main(config.copy(), params)
            
            experiment_result = {
                'parameters': params,
                'metrics': metrics,
                'timestamp': kr_time
            }
            best_metrics.append(experiment_result)
            
            # Save only the experiment results
            results_file = os.path.join(experiment_dir, f'{kr_time}_optimization_results.json')
            with open(results_file, 'w') as f:
                json.dump(best_metrics, f, indent=4)
                
            print(f"Experiment {i+1} completed. Metrics: {metrics}")
            
        except Exception as e:
            print(f"Error in experiment {i+1}: {str(e)}")
            continue
    
    if best_metrics:
        best_experiment = max(best_metrics, key=lambda x: x['metrics'].get('eval_combined_score', 0))
        print("\nBest Parameter Combination:")
        print(json.dumps(best_experiment, indent=4))
        
        best_params_file = os.path.join(experiment_dir, 'best_parameters.json')
        with open(best_params_file, 'w') as f:
            json.dump(best_experiment, f, indent=4)
    
    return best_metrics

def generate_parameter_combinations():
    # Training parameters
    train_param_grid = {
        "learning_rate": [5e-5, 1e-6],
        "gradient_accumulation_steps": [1, 2]
        # "per_device_train_batch_size": [16, 32],
        # "warmup_ratio": [0.1, 0.2, 0.3],
        # "weight_decay": [0.0, 0.01, 0.02],
        # "max_grad_norm": [1.0, 1.5, 2.0],
        # "max_steps": [1000, 2000, 3000],
        # "num_train_epochs": [3, 5, 7]
    }
    



    # Evaluation parameters
    eval_param_grid = {
        "num_beams": [4, 6],                     # Typically 2-6
        "no_repeat_ngram_size": [2, 3],             # Typically 2-3
        "length_penalty": [1.0, 1.2],          # Typically 0.5-2.0
        # "repetition_penalty": [1.0, 1.2, 1.5],      # Typically 1.0-1.5
        "max_length": [100, 150]               # Should be reasonable length
        # "min_length": [10, 20]
    }
    
    # Get all possible combinations
    train_keys = train_param_grid.keys()
    train_values = train_param_grid.values()
    eval_keys = eval_param_grid.keys()
    eval_values = eval_param_grid.values()
    
    train_combinations = list(product(*train_values))
    eval_combinations = list(product(*eval_values))
    
    # Combine training and evaluation parameters
    param_combinations = []
    for train_combo in train_combinations:
        train_dict = dict(zip(train_keys, train_combo))
        for eval_combo in eval_combinations:
            eval_dict = dict(zip(eval_keys, eval_combo))
            param_combinations.append({
                "training": train_dict,
                "evaluation": {"generation_params": eval_dict}
            })
    
    return param_combinations


if __name__ == "__main__":
    try:
        add_safe_globals([DatasetForTrain, DatasetForVal])
        run_parameter_optimization(loaded_config)
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        clean_resources()
    except Exception as e:
        print(f"\nAn error occurred: {str(e)}")
        clean_resources()
        raise

    

# if __name__ == "__main__":
#     main(loaded_config)






