import pandas as pd; import time, os; from tqdm import tqdm; from openai import OpenAI
from rouge import Rouge;import wandb;from pathlib import Path; import csv;from dotenv import load_dotenv
project_folder="/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2"
val_result_path=f"{project_folder}/Daun/dev/solar_basic/solar_basic_RAG/val"
load_dotenv();client=OpenAI(api_key=os.getenv("upstage"),base_url="https://api.upstage.ai/v1/solar")
train_df=pd.read_csv(f"{project_folder}/src/data/train_dh_v1.csv"); val_df=pd.read_csv(f"{project_folder}/src/data/dev_dh.csv")
file_name=(os.path.basename(__file__))
wandb_dir= Path(f"{project_folder}/wandb");wandb_dir.mkdir(parents=True, exist_ok=True)
wandb.init(project="NLP_Daun",name=file_name,dir=wandb_dir,config={"Python_file_name":file_name})
def build_prompt(sample_dialogue1,sample_summary1,dialogue): # 4) build_prompt 프롬프트 생성 함수 정의
        system_prompt = "You are a expert in the field of dialogue summarization, summarize the given dialogue in a concise manner. Follow the user's instruction carefully and provide a summary that is relevant to the dialogue."
        few_shot_user_prompt_1 = (
            "Following the instructions below, summarize the given document.\n"
            "Instructions:\n"
            "1. Read the provided sample dialogue and corresponding summary.\n"
            "2. Read the dialogue carefully.\n"
            "3. Following the sample's style of summary, provide a concise summary of the given dialogue. Be sure that the summary is simple but captures the essence of the dialogue.\n\n"
            "Dialogue:\n"
            f"{sample_dialogue1}\n\n" 
            "Summary:\n")       
        few_shot_assistant_prompt_1 = sample_summary1
        user_prompt = ( 
            "Dialogue:\n"
            f"{dialogue}\n\n"
            "Summary:\n")    
        return [{"role": "system", "content": system_prompt},
            {"role": "user", "content": few_shot_user_prompt_1},
            {"role": "assistant", "content": few_shot_assistant_prompt_1},
            {"role": "user", "content": user_prompt}]
def summarization(sample_dialogue1,sample_summary1,dialogue): # 3) Summarization API호출 함수 정의
    summary = client.chat.completions.create(model="solar-1-mini-chat",
        messages=build_prompt(sample_dialogue1,sample_summary1,dialogue),
        temperature=0.2, top_p=0.3); return summary.choices[0].message.content
def inference(sample_dialogue1,sample_summary1): # 2) 추론 함수 정의
    start_time=time.time(); f1_list=[]
    for idx, row in tqdm(val_df.iterrows(),total=len(val_df)): # 2) 요약 실행 함수를 검증셋 dialogue row수 499만큼 호출
        dialogue=row['dialogue']
        pred=summarization(sample_dialogue1,sample_summary1,dialogue)        
        gold=row['summary']
        rouge=Rouge()
        results=rouge.get_scores(pred,gold,avg=True)
        f1_list.append(sum(value["f"] for key,value in results.items()) / len(results))
        if (idx + 1) % 100 == 0:   # Rate limit 방지를 위해 1분 동안 최대 100개의 요청을 보내도록 합니다.
            end_time = time.time()
            elapsed_time = end_time-start_time            
            if elapsed_time < 60:
                wait_time = 60 - elapsed_time + 5
                print(f"Elapsed time: {elapsed_time:.2f} sec")
                print(f"Waiting for {wait_time} sec")
                time.sleep(wait_time)  
            start_time=time.time()          
    f1_average=sum(f1_list)/len(f1_list) if len(f1_list) > 0 else 0
    return f1_average
val_path="/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/Daun/dev/solar_basic/solar_basic_RAG/val/val.csv"
if __name__=="__main__":
    f1_average_list=[] #4987부터 좋은 점수 예상하여 4987부터 시작
    for trn_idx, row in train_df.iloc[4987:].iterrows(): # 1) train dialogue 12,457세트를 하나씩 돌면서 어느 것이 one-shot 재료로 최상인지 검증
        sample_dialogue1=row['dialogue'];sample_summary1=row['summary']
        f1_average=inference(sample_dialogue1,sample_summary1);
        print(f"train_index:{trn_idx}\t");print("f1_score:{f1_average}\n");print(f"Sample Dialogue1:{sample_dialogue1}\n");print(f"Sample Summary1:{sample_summary1}\n")
        with open(val_path, mode='a', newline='', encoding='utf-8-sig') as file:
            writer = csv.writer(file).writerow([row['fname'], round(f1_average, 2)])
        wandb.log({"train_number":trn_idx,"f1_item":f1_average})
