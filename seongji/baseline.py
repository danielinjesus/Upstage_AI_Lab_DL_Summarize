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
from pytz import timezone

import optuna
import functools
import random
import numpy as np
import gc 

run_name = "baseline"
team_name = "byte_busters"
team_project = "NLP_SEONGJI"
device = torch.device('cuda:0' if torch.cuda.is_available()  else 'cpu')
error_log_file_path = 'oom_error_log.csv'

def clear_gpu_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        print("CUDA Cache Cleared")

def fix_random_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # CUDA 연산에도 시드를 고정
    torch.backends.cudnn.deterministic = True  # deterministic 연산 모드로 설정
    torch.backends.cudnn.benchmark = False  # 벤치마크 모드 비활성화
    print(f"Random Seed Fixed: {seed}")

def delete_model(model):
    del model
    clear_gpu_cache()
    gc.collect()  # Python의 GC가 메모리 해제를 도울 수 있음
    print("Model Deleted and Memory Cleared")

class Preprocess:
    def __init__(self, bos_token : str, eos_token : str) -> None:
        self.bos_token = bos_token
        self.eos_token = eos_token
    
    @staticmethod
    def make_set_as_df(file_path, is_train = True):
        if is_train:
            df = pd.read_csv(file_path)
            train_df = df[['fname', 'dialogue', 'summary']]
            return train_df
        else: 
            df = pd.read_csv(file_path)
            test_df = df [['fname', 'dialogue']]
            return test_df

    def make_input(self, dataset, is_test = False):
        if is_test:
            encoder_input = dataset['dialogue']
            decoder_input = [self.bos_token] * len(dataset['dialogue'])
            return encoder_input.tolist(), list(decoder_input)
        else:
            encoder_input = dataset['dialogue']
            decoder_input = dataset['summary'].apply(lambda x : self.bos_token + str(x)) # Ground truth를 디코더의 input으로 사용하여 학습합니다.
            decoder_output = dataset['summary'].apply(lambda x : str(x) + self.eos_token)
            return encoder_input.tolist(), decoder_input.tolist(), decoder_output.tolist()
 
class DatasetForTrain(Dataset):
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

def prepare_train_dataset(config, preprocessor, data_path, tokenizer):
    train_file_path = os.path.join(data_path,'train_cleaned.csv')
    val_file_path = os.path.join(data_path,'valid_cleaned.csv')

    # train, validation에 대해 각각 데이터프레임을 구축합니다.
    train_data = preprocessor.make_set_as_df(train_file_path)
    val_data = preprocessor.make_set_as_df(val_file_path)

    print('-'*150)
    print(f'train_data:\n {train_data["dialogue"][0]}')
    print(f'train_label:\n {train_data["summary"][0]}')

    print('-'*150)
    print(f'val_data:\n {val_data["dialogue"][0]}')
    print(f'val_label:\n {val_data["summary"][0]}')

    encoder_input_train , decoder_input_train, decoder_output_train = preprocessor.make_input(train_data)
    encoder_input_val , decoder_input_val, decoder_output_val = preprocessor.make_input(val_data)
    print('-'*10, 'Load data complete', '-'*10,)

    tokenized_encoder_inputs = tokenizer(encoder_input_train, return_tensors="pt", padding=True,
                            add_special_tokens=True, truncation=True, max_length=config['tokenizer']['encoder_max_len'], return_token_type_ids=False)
    tokenized_decoder_inputs = tokenizer(decoder_input_train, return_tensors="pt", padding=True,
                        add_special_tokens=True, truncation=True, max_length=config['tokenizer']['decoder_max_len'], return_token_type_ids=False)
    tokenized_decoder_ouputs = tokenizer(decoder_output_train, return_tensors="pt", padding=True,
                        add_special_tokens=True, truncation=True, max_length=config['tokenizer']['decoder_max_len'], return_token_type_ids=False)

    train_inputs_dataset = DatasetForTrain(tokenized_encoder_inputs, tokenized_decoder_inputs, tokenized_decoder_ouputs,len(encoder_input_train))

    val_tokenized_encoder_inputs = tokenizer(encoder_input_val, return_tensors="pt", padding=True,
                        add_special_tokens=True, truncation=True, max_length=config['tokenizer']['encoder_max_len'], return_token_type_ids=False)
    val_tokenized_decoder_inputs = tokenizer(decoder_input_val, return_tensors="pt", padding=True,
                        add_special_tokens=True, truncation=True, max_length=config['tokenizer']['decoder_max_len'], return_token_type_ids=False)
    val_tokenized_decoder_ouputs = tokenizer(decoder_output_val, return_tensors="pt", padding=True,
                        add_special_tokens=True, truncation=True, max_length=config['tokenizer']['decoder_max_len'], return_token_type_ids=False)

    val_inputs_dataset = DatasetForVal(val_tokenized_encoder_inputs, val_tokenized_decoder_inputs, val_tokenized_decoder_ouputs,len(encoder_input_val))

    print('-'*10, 'Make dataset complete', '-'*10,)
    return train_inputs_dataset, val_inputs_dataset

def compute_metrics(config,tokenizer,pred):
    rouge = Rouge()
    predictions = pred.predictions
    labels = pred.label_ids

    predictions[predictions == -100] = tokenizer.pad_token_id
    labels[labels == -100] = tokenizer.pad_token_id

    decoded_preds = tokenizer.batch_decode(predictions, clean_up_tokenization_spaces=True)
    labels = tokenizer.batch_decode(labels, clean_up_tokenization_spaces=True)

    # 정확한 평가를 위해 미리 정의된 불필요한 생성토큰들을 제거합니다.
    replaced_predictions = decoded_preds.copy()
    replaced_labels = labels.copy()
    remove_tokens = config['inference']['remove_tokens']
    for token in remove_tokens:
        replaced_predictions = [sentence.replace(token," ") for sentence in replaced_predictions]
        replaced_labels = [sentence.replace(token," ") for sentence in replaced_labels]

    print('-'*150)
    print(f"PRED: {replaced_predictions[0]}")
    print(f"GOLD: {replaced_labels[0]}")
    print('-'*150)
    print(f"PRED: {replaced_predictions[1]}")
    print(f"GOLD: {replaced_labels[1]}")
    print('-'*150)
    print(f"PRED: {replaced_predictions[2]}")
    print(f"GOLD: {replaced_labels[2]}")

    # 최종적인 ROUGE 점수를 계산합니다.
    results = rouge.get_scores(replaced_predictions, replaced_labels,avg=True)

    # ROUGE 점수 중 F-1 score를 통해 평가합니다.
    result = {key: value["f"] for key, value in results.items()}
    return result

def load_tokenizer_and_model_for_train(config,device):
    print('-'*10, 'Load tokenizer & model', '-'*10,)
    print('-'*10, f'Model Name : {config["general"]["model_name"]}', '-'*10,)
    model_name = config['general']['model_name']
    bart_config = BartConfig().from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    generate_model = BartForConditionalGeneration.from_pretrained(config['general']['model_name'],config=bart_config)

    special_tokens_dict={'additional_special_tokens':config['tokenizer']['special_tokens']}
    tokenizer.add_special_tokens(special_tokens_dict)

    generate_model.resize_token_embeddings(len(tokenizer)) # 사전에 special token을 추가했으므로 재구성 해줍니다.
    generate_model.to(device)
    print(generate_model.config)

    print('-'*10, 'Load tokenizer & model complete', '-'*10,)
    return generate_model , tokenizer

def load_trainer_for_train(config,generate_model,tokenizer,train_inputs_dataset,val_inputs_dataset):
    print('-'*10, 'Make training arguments', '-'*10,)
    training_args = Seq2SeqTrainingArguments(
                output_dir=config['general']['output_dir'], # model output directory
                overwrite_output_dir=config['training']['overwrite_output_dir'],
                num_train_epochs=config['training']['num_train_epochs'],  # total number of training epochs
                learning_rate=config['training']['learning_rate'], # learning_rate
                per_device_train_batch_size=config['training']['per_device_train_batch_size'], # batch size per device during training
                per_device_eval_batch_size=config['training']['per_device_eval_batch_size'],# batch size for evaluation
                warmup_ratio=config['training']['warmup_ratio'],  # number of warmup steps for learning rate scheduler
                weight_decay=config['training']['weight_decay'],  # strength of weight decay
                lr_scheduler_type=config['training']['lr_scheduler_type'],
                optim =config['training']['optim'],
                gradient_accumulation_steps=config['training']['gradient_accumulation_steps'],
                evaluation_strategy=config['training']['evaluation_strategy'], # evaluation strategy to adopt during training
                save_strategy =config['training']['save_strategy'],
                save_total_limit=config['training']['save_total_limit'], # number of total save model.
                fp16=config['training']['fp16'],
                load_best_model_at_end=config['training']['load_best_model_at_end'], # 최종적으로 가장 높은 점수 저장
                seed=config['training']['seed'],
                logging_dir=config['training']['logging_dir'], # directory for storing logs
                logging_strategy=config['training']['logging_strategy'],
                predict_with_generate=config['training']['predict_with_generate'], #To use BLEU or ROUGE score
                generation_max_length=config['training']['generation_max_length'],
                do_train=config['training']['do_train'],
                do_eval=config['training']['do_eval'],
                report_to=config['training']['report_to'] # (선택) wandb를 사용할 때 설정합니다.
            )

    os.environ["WANDB_LOG_MODEL"]="true"
    os.environ["WANDB_WATCH"]="false"

    # MyCallback = EarlyStoppingCallback(
    #     early_stopping_patience=config['training']['early_stopping_patience'],
    #     early_stopping_threshold=config['training']['early_stopping_threshold']
    # )
    print('-'*10, 'Make training arguments complete', '-'*10,)
    print('-'*10, 'Make trainer', '-'*10,)

    trainer = Seq2SeqTrainer(
        model=generate_model, # 사용자가 사전 학습하기 위해 사용할 모델을 입력합니다.
        args=training_args,
        train_dataset=train_inputs_dataset,
        eval_dataset=val_inputs_dataset,
        compute_metrics = lambda pred: compute_metrics(config,tokenizer, pred),
        # callbacks = [MyCallback]
    )
    
    print('-'*10, 'Make trainer complete', '-'*10,)

    return trainer

def get_name_format(name, local_time = datetime.now(timezone("Asia/Seoul"))):
    return f"{name}_{local_time.strftime('%m/%d/%H/%M')}"

def get_wandb_info(config, team_project = "llm_2", team_name = "byte_busters", my_name = 'JHI'):
    # Trainer 클래스를 불러옵니다.
    run_name = f"{my_name}_{config['general']['model_name']}"
    return team_name, team_project, get_name_format(run_name)

def train(config) :
    # 사용할 device를 정의합니다.
    print('-'*10, f'device : {device}', '-'*10,)
    print(torch.__version__)

    # 사용할 모델과 tokenizer를 불러옵니다.
    generate_model , tokenizer = load_tokenizer_and_model_for_train(config,device)
    print('-'*10,"tokenizer special tokens : ",tokenizer.special_tokens_map,'-'*10)

    # 학습에 사용할 데이터셋을 불러옵니다.
    preprocessor = Preprocess(config['tokenizer']['bos_token'], config['tokenizer']['eos_token']) # decoder_start_token: str, eos_token: str
    data_path = config['general']['data_path']
    train_inputs_dataset, val_inputs_dataset = prepare_train_dataset(config,preprocessor, data_path, tokenizer)

    run_name = f"{my_name}_{config['general']['model_name']}"
    wandb.init(entity=team_name, project=team_project, name= get_name_format(run_name))
    
    trainer = load_trainer_for_train(config, generate_model,tokenizer,train_inputs_dataset,val_inputs_dataset)
    trainer.train()  

    wandb.finish()
    return generate_model, tokenizer

def prepare_test_dataset(config,preprocessor, tokenizer):

    test_file_path = os.path.join(config['general']['data_path'],'test.csv')

    test_data = preprocessor.make_set_as_df(test_file_path,is_train=False)
    test_id = test_data['fname']

    print('-'*150)
    print(f'test_data:\n{test_data["dialogue"][0]}')
    print('-'*150)

    encoder_input_test , decoder_input_test = preprocessor.make_input(test_data,is_test=True)
    print('-'*10, 'Load data complete', '-'*10,)

    test_tokenized_encoder_inputs = tokenizer(encoder_input_test, return_tensors="pt", padding=True,
                    add_special_tokens=True, truncation=True, max_length=config['tokenizer']['encoder_max_len'], return_token_type_ids=False,)
    test_tokenized_decoder_inputs = tokenizer(decoder_input_test, return_tensors="pt", padding=True,
                    add_special_tokens=True, truncation=True, max_length=config['tokenizer']['decoder_max_len'], return_token_type_ids=False,)

    test_encoder_inputs_dataset = DatasetForInference(test_tokenized_encoder_inputs, test_id, len(encoder_input_test))
    print('-'*10, 'Make dataset complete', '-'*10,)

    return test_data, test_encoder_inputs_dataset

def load_tokenizer_and_model_for_test(config,device):
    print('-'*10, 'Load tokenizer & model', '-'*10,)

    model_name = config['general']['model_name']
    ckt_path = config['inference']['ckt_path']
    print('-'*10, f'Model Name : {model_name}', '-'*10,)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    special_tokens_dict = {'additional_special_tokens': config['tokenizer']['special_tokens']}
    tokenizer.add_special_tokens(special_tokens_dict)

    generate_model = BartForConditionalGeneration.from_pretrained(ckt_path)
    generate_model.resize_token_embeddings(len(tokenizer))
    generate_model.to(device)
    print('-'*10, 'Load tokenizer & model complete', '-'*10,)

    return generate_model , tokenizer

def inference(config, generate_model, tokenizer):
    print('-'*10, f'device : {device}', '-'*10,)
    print(torch.__version__)

    if config['inference']['ckt_path'] != "model ckt path":
        generate_model , tokenizer = load_tokenizer_and_model_for_test(config,device)

    data_path = config['general']['data_path']
    preprocessor = Preprocess(config['tokenizer']['bos_token'], config['tokenizer']['eos_token'])

    test_data, test_encoder_inputs_dataset = prepare_test_dataset(config,preprocessor, tokenizer)
    dataloader = DataLoader(test_encoder_inputs_dataset, batch_size=config['inference']['batch_size'])

    summary = []
    text_ids = []
    with torch.no_grad():
        for item in tqdm(dataloader):
            text_ids.extend(item['ID'])
            generated_ids = generate_model.generate(input_ids=item['input_ids'].to('cuda:0'),
                            no_repeat_ngram_size=config['inference']['no_repeat_ngram_size'],
                            early_stopping=config['inference']['early_stopping'],
                            max_length=config['inference']['generate_max_length'],
                            num_beams=config['inference']['num_beams'],
                        )
            for ids in generated_ids:
                result = tokenizer.decode(ids)
                summary.append(result)

    # 정확한 평가를 위하여 노이즈에 해당되는 스페셜 토큰을 제거합니다.
    remove_tokens = config['inference']['remove_tokens']
    preprocessed_summary = summary.copy()
    for token in remove_tokens:
        preprocessed_summary = [sentence.replace(token," ") for sentence in preprocessed_summary]

    output = pd.DataFrame(
        {
            "fname": test_data['fname'],
            "summary" : preprocessed_summary,
        }
    )
    result_path = config['inference']['result_path']
    if not os.path.exists(result_path):
        os.makedirs(result_path)
    output.to_csv(os.path.join(result_path, "output.csv"), index=False)

    return output

def test(config, generate_model, tokenizer):
    output = inference(config, generate_model, tokenizer)
    output

# OOM 오류 기록 함수
def log_oom_error(trial_number, learning_rate, batch_size, warmup_ratio, weight_decay, num_train_epochs):
    # 오류 데이터 준비
    error_data = {
        "trial_number": trial_number,
        "lr" : learning_rate,
        "batch_size": batch_size,
        "warmup_ratio": warmup_ratio,
        "weight_decay": weight_decay,
        "num_train_epochs": num_train_epochs
    }

    # 로그 파일이 없는 경우 새로 생성
    if not os.path.exists(error_log_file_path):
        df = pd.DataFrame(columns=["trial_number", "lr", "batch_size", 
                                   "warmup_ratio", "weight_decay", "num_train_epochs"])
        df.to_csv(error_log_file_path, index=False)

    # 기존 로그 파일 읽기
    df = pd.read_csv(error_log_file_path)

    # 새로운 데이터 추가
    df = pd.concat([df, pd.DataFrame([error_data])], ignore_index=True)

    # 파일로 저장
    df.to_csv(error_log_file_path, index=False)

#토크나이저나 데이터 전처리, 모델까지 하이퍼파라미터 적용해볼수 있기 떄문에 현재는 임시라는 temp 를 붙여서 사용
best_rouge_avg = float('-inf')

def objective(trial, config):
    global best_rouge_avg 
    model , tokenizer = load_tokenizer_and_model_for_train(config,device)
    preprocessor = Preprocess(config['tokenizer']['bos_token'], config['tokenizer']['eos_token']) # decoder_start_token: str, eos_token: str
    data_path = config['general']['data_path']
    train_dataset, val_dataset = prepare_train_dataset(config,preprocessor, data_path, tokenizer)

    # 튜닝 대상 하이퍼파라미터
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])  # Adjust batch size
    warmup_ratio = trial.suggest_uniform("warmup_ratio", 0.05, 0.3)  # Adjust warmup ratio
    weight_decay = trial.suggest_uniform("weight_decay", 0.01, 0.1)  # Adjust weight decay
    num_train_epochs = trial.suggest_int("num_train_epochs", 5, 20)  # Adjust number of epochs
    learning_rate = trial.suggest_loguniform("learning_rate", 1e-6, 1e-4)  # Adjust learning rate
    gradient_accumulation_steps = trial.suggest_int("gradient_accumulation_steps", 1, 4)  # Adjust gradient accumulation steps
    lr_scheduler_type = trial.suggest_categorical("lr_scheduler_type", ["linear", "cosine", "constant"])  # Adjust learning rate scheduler

    # Update training args with tuned hyperparameters
    training_args = Seq2SeqTrainingArguments(
        output_dir=config['general']['output_dir'], # model output directory
        overwrite_output_dir=config['training']['overwrite_output_dir'],
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        lr_scheduler_type=lr_scheduler_type,
        optim =config['training']['optim'],
        gradient_accumulation_steps=gradient_accumulation_steps,
        evaluation_strategy=config['training']['evaluation_strategy'],
        save_strategy =config['training']['save_strategy'],
        save_total_limit=config['training']['save_total_limit'], # number of total save model.          
        fp16=config['training']['fp16'],
        load_best_model_at_end=config['training']['load_best_model_at_end'], # 최종적으로 가장 높은 점수 저장
        seed=config['training']['seed'],
        logging_dir=config['training']['logging_dir'], # directory for storing logs
        logging_strategy=config['training']['logging_strategy'],
        predict_with_generate=config['training']['predict_with_generate'], #To use BLEU or ROUGE score
        generation_max_length=config['training']['generation_max_length'],
        do_train=config['training']['do_train'],
        do_eval=config['training']['do_eval'],
        report_to=config['training']['report_to'] # (선택) wandb를 사용할 때 설정합니다.
    )

    # Trainer 설정
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics = lambda pred: compute_metrics(config,tokenizer, pred),
    )

    try:
        trainer.train()
        eval_results = trainer.evaluate()

        # ROUGE 점수 계산 (1, 2, L의 평균)
        rouge1 = eval_results.get("eval_rouge-1", 0)
        rouge2 = eval_results.get("eval_rouge-2", 0)
        rougeL = eval_results.get("eval_rouge-l", 0)
        rouge_avg = (rouge1 + rouge2 + rougeL) / 3  # 평균 계산

        # Wandb에 로그 기록
        wandb.log({
            "rouge1": rouge1,
            "rouge2": rouge2,
            "rougeL": rougeL,
            "rouge_avg": rouge_avg,
            "batch_size": batch_size,
            "warmup_ratio": warmup_ratio,
            "weight_decay": weight_decay,
            "learning_rate": learning_rate,
            "num_train_epochs": num_train_epochs,
            "gradient_accumulation_steps": gradient_accumulation_steps,  # Add this if it's part of your config
            "learning_rate_scheduler": lr_scheduler_type
        })

        print(f"rouge1 : {rouge1}, rouge2 : {rouge2}, rougeL : {rougeL}, rouge_avg : {rouge_avg}")

        # 최고 ROUGE 값을 기록한 모델을 임시로 저장
        if rouge_avg > best_rouge_avg:
            best_rouge_avg = rouge_avg
            model_save_path = "best_model.pth"
            model.save_pretrained(model_save_path)
            print(f"Saving model with rouge_avg: {rouge_avg}")
    
    except torch.cuda.OutOfMemoryError:
        print(f"{trial.number} - CUDA Out of Memory. Cleaning up and continuing with the next trial.")
       
        log_oom_error(trial.number, learning_rate, batch_size, warmup_ratio, weight_decay, num_train_epochs)
        delete_model(model)
        return float("inf")


    delete_model(model)
    return rouge_avg

def hyperparameter_tunging(config):
    wandb.init(entity=team_name, project=team_project, name=get_name_format(name=run_name), config=config)
    
    study = optuna.create_study(direction="maximize")
    study.optimize(functools.partial(objective, config=config), n_trials=50)

    best_params = study.best_params
    config['training']['batch_size'] = best_params['batch_size']
    config['training']['warmup_ratio'] = best_params['warmup_ratio']
    config['training']['weight_decay'] = best_params['weight_decay']
    config['training']['num_train_epochs'] = best_params['num_train_epochs']
    config['training']['learning_rate'] = best_params['learning_rate']
    config['training']['gradient_accumulation_steps'] = best_params['gradient_accumulation_steps']
    config['training']['lr_scheduler_type'] = best_params['lr_scheduler_type']
    
    wandb.config.update(config, allow_val_change=True)
    wandb.finish()

    return config

if __name__ == "__main__":
    is_auto = True

    clear_gpu_cache()
    fix_random_seed()

    wandb.login(key="f46d8b1a7f8142e0e5b9c9506aab65adf6ea04bb")
    
    with open("./config.yaml", "r") as file:
        loaded_config = yaml.safe_load(file)
    
    setting_config = loaded_config
    
    if is_auto == True :
        setting_config = hyperparameter_tunging(loaded_config)
        generate_model, tokenizer = train(setting_config)
        test(setting_config, generate_model, tokenizer) 
    else:    
        user_input = input("try hyperparameter_tunging(y/n) : ")
        if user_input == 'y' or user_input == 'Y':
            setting_config = hyperparameter_tunging(loaded_config)

        generate_model, tokenizer = train(setting_config)

        user_input = input("try load chk_pth(y/n) : ")
        if user_input == 'y' or user_input == 'Y':
            setting_config['inference']['ckt_path'] = input("ckt_path 설정 : ")
            
        test(setting_config, generate_model, tokenizer)
