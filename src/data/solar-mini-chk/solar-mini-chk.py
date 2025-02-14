# %%
import pandas as pd; import time, os; from tqdm import tqdm; from openai import OpenAI;from dotenv import load_dotenv; import re; import openai
train_df = pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/train_dh_v3.csv")
load_dotenv(); client = OpenAI(api_key=os.getenv("upstage"), base_url="https://api.upstage.ai/v1/solar")
file_name = (os.path.basename(__file__))
def build_prompt(dialogue, summary):
    system_prompt = "너는 대화요약이 잘 되었는지 점검하는 전문가야. 대화와 요약을 보고 요약이 대화를 제대로 represent 하고 핵심을 요약했으면 '1' 그렇지 않고 요약문이 대화문과 관련없는 내용이면 '0'을 반환해. No other characters must be included other than '1' or '0'"    
    few_shot_user_prompt_1 = """\n\n
    dialogue: \n
    #Person1#: 오늘 저녁에 뭐 먹을 거야?\n
    #Person2#: 뭐 요리 할 건데?\n
    #Person1#: 아무것도 안 만들 거야.\n
    #Person2#: 먹을 계획이라면, 만들어야지.\n
    #Person1#: 뭘 요리해야 하지?\n
    #Person2#: 뭘 먹고 싶은데?\n
    #Person1#: 나는 치킨과 감자가 먹고 싶어.\n
    #Person2#: 맛있겠는데.\n
    #Person1#: 너 언제 만들 거야?\n
    #Person2#: 나는 오늘 저녁에 요리할 계획이 없어.\n
    #Person1#: 좋아, 내가 만들게.\n
    #Person2#: 그럴 거란 걸 이미 알고 있었어.\n\n
    summary: \n
    #Person2#는 오늘 저녁에 요리할 계획이 없으므로, #Person1#이 만들 것이다.\n """   
    few_shot_assistant_prompt_1 = "1"
    few_shot_user_prompt_2 = """\n\n
    dialogue: \n
    #Person1#: 오늘 하루가 너무 길었어, 술 한 잔 하러 가고 싶어.\n
    #Person2#: 좋은 생각이야! 피터, 나도 술이 필요해.\n
    #Person1#: 길 건너편에 있는 새로운 바 어때?\n
    #Person2#: 좋아. 거기 음식도 훌륭하더라고.\n
    #Person1#: 동의해, 나 지난 주에 점심을 거기서 먹었어.\n
    #Person2#: 훌륭해! 그게 좋은 생각이야.\n\n
    summary: \n#Person2#는 담배 생산을 중단하는 것을 지지하지만, #Person1#은 이것이 국가 경제에 영향을 미칠 것이라고 생각하고 담배 팩에 경고문을 인쇄하는 것을 제안합니다\n"""
    few_shot_assistant_prompt_2 = "0"
    user_prompt = f"""
        Dialogue:\n
        {dialogue}\n\n
        Summary:\n
        {summary}\n\n
        """
    return [ {"role": "system", "content": system_prompt},
        {"role": "user", "content": few_shot_user_prompt_1},
        {"role": "assistant", "content": few_shot_assistant_prompt_1},
        {"role": "user", "content": few_shot_user_prompt_2},
        {"role": "assistant", "content": few_shot_assistant_prompt_2},
        {"role": "user", "content": user_prompt} ]
start_time=None
def chk(idx, dialogue, summary):
    while True:
        try:
            summary = client.chat.completions.create(model="solar-1-mini-chat", messages=build_prompt(dialogue, summary), temperature=0.2, top_p=0.3)
            global start_time
            if idx == 0:
                start_time=time.time()
                print(start_time)
            if (idx + 1) % 100 == 0:   # Rate limit 방지를 위해 1분 동안 최대 100개의 요청을 보내도록 합니다.
                end_time = time.time()
                elapsed_time = end_time-start_time            
                if elapsed_time < 60:
                    wait_time = 60 - elapsed_time + 5
                    print(f"Elapsed time: {elapsed_time:.2f} sec")
                    print(f"Waiting for {wait_time} sec")
                    time.sleep(wait_time)  
                start_time=time.time()          
            # print(summary)
            return summary.choices[0].message.content        
        except openai.RateLimitError as e:
            print(f"too many requests : {e}")
            time.sleep(60)
        except Exception as e:
            print(f"effor : {e}")
            return None        
import csv; error_list=[]
if __name__ == "__main__" :     
    for row in tqdm(train_df.itertuples(index=True), total=len(train_df)):
        idx=row.Index; fname=row.fname; dialogue=row.dialogue; summary=row.summary
        # print(idx, dialogue, summary)
        result = chk(idx, dialogue, summary)
        result_01 = re.findall(r'[01]', result)
        if result_01[0] == '0':
            error_list.append(fname)
            print(fname, dialogue, summary)       
            with open("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/groundness/solar-mini-chk.csv", mode='a', newline='', encoding='utf-8-sig') as file:
                writer = csv.writer(file).writerow([fname, dialogue, summary])     
    print(f"총갯수: {len(error_list)}")    
    train_df.loc[error_list].to_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/solar-mini-chk/solar_chk.csv", index=False, encoding="utf-8-sig")
    # print(f"errors: {error_list}")
# %%