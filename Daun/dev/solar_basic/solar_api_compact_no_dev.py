import pandas as pd
import os
import time
from tqdm import tqdm
from rouge import Rouge # 모델의 성능을 평가하기 위한 라이브러리입니다.
from openai import OpenAI # openai==1.2.0
import wandb, pytz
from datetime import datetime
from pathlib import Path

file_name = (os.path.basename(__file__))
client = OpenAI(
    api_key="",
    base_url="https://api.upstage.ai/v1/solar"
)
 # %% 데이터 경로를 지정해줍니다.
DATA_PATH = "/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src"
RESULT_PATH = "/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/Daun/dev/solar_basic/solar_basic_result"

# train data의 구조와 내용을 확인합니다.
train_df = pd.read_csv(os.path.join(DATA_PATH,'train.csv')); train_df.tail()

# def build_prompt(dialogue):
#     system_prompt = "You are an expert in the field of dialogue summarization. Please summarize the following dialogue."
#     user_prompt = f"Dialogue:\n{dialogue}\n\nSummary:\n"    
#     return [ {"role": "system",
#             "content": system_prompt },
#         {"role": "user",
#          "content": user_prompt}  ]
    
# Solar Chat API를 활용해 Summarization을 수행하는 함수를 정의합니다.
def summarization(dialogue):
    summary = client.chat.completions.create(
        model="solar-1-mini-chat",
        messages=build_prompt(dialogue),
        temperature=0.1,
        top_p=0.9,
    ); return summary.choices[0].message.content

def inference():
    test_df = pd.read_csv(os.path.join(DATA_PATH, 'test.csv'))
    summary = []
    start_time = time.time()
    for idx, row in tqdm(test_df.iterrows(), total=len(test_df)):
        dialogue = row['dialogue']
        summary.append(summarization(dialogue))
        
        # Rate limit 방지를 위해 1분 동안 최대 100개의 요청을 보내도록 합니다.
        if (idx + 1) % 100 == 0:
            end_time = time.time()
            elapsed_time = end_time - start_time
            
            if elapsed_time < 60:
                wait_time = 60 - elapsed_time + 5
                print(f"Elapsed time: {elapsed_time:.2f} sec")
                print(f"Waiting for {wait_time} sec")
                time.sleep(wait_time)
            start_time = time.time()
    output = pd.DataFrame(
        {   "fname": test_df['fname'],     "summary" : summary,     }
    )
    if not os.path.exists(RESULT_PATH):
        os.makedirs(RESULT_PATH)
    file_name = os.path.splitext(os.path.basename(__file__))[0]
    output.to_csv(os.path.join(RESULT_PATH, f"{file_name}_output_solar.csv"), index=False)
    return output

# Few-shot prompt를 생성하기 위해, train data의 일부를 사용합니다.
few_shot_samples = train_df.sample(1)

sample_dialogue1 = few_shot_samples.iloc[0]['dialogue']
sample_summary1 = few_shot_samples.iloc[0]['summary']

print(f"Sample Dialogue1:\n{sample_dialogue1}\n")
print(f"Sample Summary1: {sample_summary1}\n")

# Prompt를 생성하는 함수를 수정합니다.
# def build_prompt(dialogue):
#     system_prompt = "You are a expert in the field of dialogue summarization, summarize the given dialogue in a concise manner. Follow the user's instruction carefully and provide a summary that is relevant to the dialogue."
#     user_prompt = (
#         "Following the instructions below, summarize the given document.\n"
#         "Instructions:\n"
#         "1. Read the provided sample dialogue and corresponding summary.\n"
#         "2. Read the dialogue carefully.\n"
#         "3. Following the sample's style of summary, provide a concise summary of the given dialogue.\n\n"
#         "Sample Dialogue:\n"
#         f"{sample_dialogue1}\n\n"
#         "Sample Summary:\n"
#         f"{sample_summary1}\n\n"
#         "Dialogue:\n"
#         f"{dialogue}\n\n"
#         "Summary:\n"
#     )
    
#     return [
#         {
#             "role": "system",
#             "content": system_prompt
#         },
#         {
#             "role": "user",
#             "content": user_prompt
#         }
#     ]

# Few-shot sample을 다른 방식으로 사용하여 prompt를 생성합니다.
def build_prompt(dialogue):
    system_prompt = "You are a expert in the field of dialogue summarization, summarize the given dialogue in a concise manner. Follow the user's instruction carefully and provide a summary that is relevant to the dialogue."

    few_shot_user_prompt_1 = (
        "Following the instructions below, summarize the given document.\n"
        "Instructions:\n"
        "1. Read the provided sample dialogue and corresponding summary.\n"
        "2. Read the dialogue carefully.\n"
        "3. Following the sample's style of summary, provide a concise summary of the given dialogue. Be sure that the summary is simple but captures the essence of the dialogue.\n\n"
        "Dialogue:\n"
        f"{sample_dialogue1}\n\n"
        "Summary:\n"
    )
    few_shot_assistant_prompt_1 = sample_summary1
    
    user_prompt = (
        "Dialogue:\n"
        f"{dialogue}\n\n"
        "Summary:\n"
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": few_shot_user_prompt_1},
        {"role": "assistant", "content": few_shot_assistant_prompt_1},
        {"role": "user", "content": user_prompt},
    ]

# (선택) 변경된 Prompt로 test dataset에 대한 요약을 진행합니다.
# 변경된 prompt를 통해 점수가 개선되었다면, test dataset에 대한 요약을 진행하고 제출합니다.

if __name__ == "__main__":
    output = inference()