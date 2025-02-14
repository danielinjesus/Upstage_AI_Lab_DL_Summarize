# # 3. 모델 삭제 및 메모리 해제
# def delete_model(model):
#     del model
#     torch.cuda.empty_cache()  # GPU에서 메모리 해제
#     gc.collect()  # Python의 GC가 메모리 해제를 도울 수 있음
#     print("Model Deleted and Memory Cleared")


def objective(trial, config, tokenizer, train_dataset, val_dataset, model):
    # 튜닝 대상 하이퍼파라미터
    learning_rate = trial.suggest_loguniform("learning_rate", 1e-5, 5e-4)
    num_beams = trial.suggest_int("num_beams", 2, 8)
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
    warmup_ratio = trial.suggest_uniform("warmup_ratio", 0.05, 0.3)
    weight_decay = trial.suggest_uniform("weight_decay", 0.01, 0.1)
    num_train_epochs = trial.suggest_int("num_train_epochs", 7, 20)  # 튜닝 범위 설정
    # Seq2Seq 훈련 파라미터 설정
    training_args = Seq2SeqTrainingArguments(
        output_dir=config['general']['output_dir'],
        evaluation_strategy="epoch",
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=num_train_epochs,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        save_strategy="epoch",
        predict_with_generate=True,
        logging_dir="./logs",
        logging_strategy="epoch",
        report_to="wandb",  # Wandb 사용
        seed=42,
        fp16=True
    )
    # Trainer 설정
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer
    )
    # 훈련 실행
    trainer.train()
    eval_results = trainer.evaluate()
    # ROUGE 점수 계산 (1, 2, L의 평균)
    rouge1 = eval_results.get("eval_rouge1", 0)
    rouge2 = eval_results.get("eval_rouge2", 0)
    rougeL = eval_results.get("eval_rougeL", 0)
    rouge_avg = (rouge1 + rouge2 + rougeL) / 3  # 평균 계산
    # Wandb에 로그 기록
    wandb.log({
        "rouge1": rouge1,
        "rouge2": rouge2,
        "rougeL": rougeL,
        "rouge_avg": rouge_avg,
        "learning_rate": learning_rate,
        "num_beams": num_beams,
        "batch_size": batch_size,
        "warmup_ratio": warmup_ratio,
        "weight_decay": weight_decay,
        "num_train_epochs": num_train_epochs,
    })
    # 최고 ROUGE 값을 기록한 모델을 임시로 저장
    if rouge_avg > objective.best_rouge_avg:
        objective.best_rouge_avg = rouge_avg
        model_save_path = "best_model.pth"
        model.save_pretrained(model_save_path)
        print(f"Saving model with rouge_avg: {rouge_avg}")
    delete_model(model)
    return rouge_avg
def hyperparameter_tunging(config):
    generate_model , tokenizer = load_tokenizer_and_model_for_train(config,device)
    preprocessor = Preprocess(config['tokenizer']['bos_token'], config['tokenizer']['eos_token']) # decoder_start_token: str, eos_token: str
    data_path = config['general']['data_path']
    train_dataset, val_dataset = prepare_train_dataset(config,preprocessor, data_path, tokenizer)
    wandb.init(entity=team_name, project=team_project, name=get_name_format("HPT"), config = config)
    study = optuna.create_study(direction="maximize")
    study.optimize(functools.partial(objective, config=config, tokenizer=tokenizer,
                           train_dataset=train_dataset, val_dataset=val_dataset, model=generate_model), n_trials=10)
    best_params = study.best_params
    config['training']['learning_rate'] = best_params['learning_rate']
    config['inference']['num_beams'] = best_params['num_beams']
    config['training']['batch_size'] = best_params['batch_size']
    config['training']['warmup_ratio'] = best_params['warmup_ratio']
    config['training']['weight_decay'] = best_params['weight_decay']
    config['training']['num_train_epochs'] = best_params['num_train_epochs']
    wandb.config.update(config)
    wandb.finish()
    return config


