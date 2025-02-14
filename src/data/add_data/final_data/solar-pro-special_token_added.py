# %%
import pandas as pd; import time, os; from tqdm import tqdm; from openai import OpenAI;from dotenv import load_dotenv; import re; import openai
full_v2 = pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/add_data/final_data/full_data_12941_v3.csv")
load_dotenv(); client = OpenAI(api_key=os.getenv("upstage"), base_url="https://api.upstage.ai/v1/solar")
file_name = (os.path.basename(__file__))
def build_prompt(dialogue, summary):
    system_prompt = """
    1. 너는 대화에서 발화자의 정보를 포함해서 요약하는 전문가야.
    2. [대화]와 [요약]을 봐.
    3. [요약]문에 주어가 없으면,
        3-1. [대화]에서 실제이름, 엄마, 할머니 등 발화자의 고유 호칭이 나와있으면 그걸 삽입하여 [요약]을 수정해
        3-2. [대화]에서 고유 호칭이 없으면 #Person1#, #Person2# 같은 이름을 추가하여 [요약]을 수정해
    """
    user_prompt1 = f"""
    [대화]:\n\n
    #Person1#: 그렇게 늦게자는데 알람을 왜 일곱시반에맞춰??????\n
    #Person2#: 아 오전에 시간 맞고 괜찮은 알바있으면 하려고\n
    #Person2#: 일찍 일어나는 연습해놓는거야\n
    #Person1#: 너무 피곤할것같당\n
    #Person1#: 그렇게 늦게자는거 안좋은데\n
    #Person2#: 그렇게 피곤하면 바로바로 잠 잘 수있을꺼같아서 ㅋㅋ\n
    #Person2#: 맞어......\n
    #Person2#: 나 초등학교때까진 9시 칼취침이였는데\n
    #Person2#: 20년 전이라고 얘기하지마!\n
    #Person1#: 초등학교때...\n
    #Person1#: 강산이변해도 두번이나 변했네요\n
    #Person1#: 하핫\n
    #Person2#: 그런말 안해도되.....\n
    #Person1#: 근데 사람들잘때 같이자고 일어날때 같이일어나는게 제일좋은데\n
    #Person1#: 오빠 너무 늦게잔다\n
    [요약]:\n
    7시 반 알람은 일찍 일어나는 연습이라고 하니 사람들 잘 때 같이 자고 같이 일어나는 게 좋은 것이라 한다.\n
    [수정요약]:\n
    """    
    assistant_prompt1 = "#Person2#가 7시 반 알람은 일찍 일어나는 연습이라고 하니 #Person1#이 사람들 잘 때 같이 자고 같이 일어나는 게 좋은 것이라 한다."
    
    user_prompt2 = f"""
    [대화]:\n
    #Person1#: 제임스, 저기 있는 그 여자를 봐! 예쁘지 않아?\n
    #Person2#: 누구? 빨간 옷 입은 여자 말이야, 아니면 파란 옷 입은 여자?\n
    #Person1#: 아니, 그들 뒤에 있는 흰 옷 입은 여자 말이야. 정말 예쁘다.\n
    #Person2#: 아, 그건 메리야. 내 여동생 안나의 친구야.\n
    #Person1#: 그럼 너 그 여자 알아?\n
    #Person2#: 그래, 안나가 지난 일요일에 우리 집에 그녀를 초대했어. 잠시 동안 이야기했었지. 나를 기억하고 있을 거야. 그녀를 너에게 소개해줄까?\n
    #Person1#: 좋아.\n\n
    [요약]:\n
    예쁜 여자를 보았다. 그녀가 자신의 여동생의 친구라며 그녀를 소개하고 싶어한다.\n\n
    [수정요약]:\n
    """
    assistant_prompt2 = "#Person1#은 예쁜 여자를 보았다. 제임스는 그녀가 자신의 여동생의 친구라며 #Person1#에게 그녀를 소개하고 싶어한다."
    user_prompt3 =f"""
    [대화]:\n
    {dialogue}\n\n
    [요약]:\n
    {summary}\n\n
    [수정요약]:\n
    """        
    return [ {"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt1},
            {"role": "user", "content": assistant_prompt1}, {"role": "user", "content": user_prompt2},
            {"role": "user", "content": assistant_prompt2}, {"role": "user", "content": user_prompt3}]
start_time=time.time()
MAX_RETRIES=5
error_list=[]
def chk(idx, fname, dialogue, summary):
    retry_count=0
    while retry_count < MAX_RETRIES:
        try:
            summary = client.chat.completions.create(model="solar-pro", messages=build_prompt(dialogue, summary), temperature=0.2, top_p=0.3)
            # print(summary)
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
            retry_count+=1
            print(f"effor : {e}",end=" "); print(f"Elapsed time: {elapsed_time:.2f} sec", end=" ");
            print(f"start time {start_time} sec",end=" ");
            time.sleep(60)
    print(f"Max retries reached. skipping {fname} row.")
    return "No"
import csv
if __name__ == "__main__" :     
    with open("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/add_data/final_data/full_data_12941_v3_1.csv.csv", mode='a', newline='', encoding='utf-8-sig') as file:
        writer = csv.writer(file)
        writer.writerow(['fname', 'dialogue', 'summary'])
        for row in tqdm(full_v2.itertuples(index=True), total=len(full_v2)):
            idx=row.Index; fname=row.fname; dialogue=row.dialogue; summary=row.summary
            revised_summary = chk(idx, fname, dialogue, summary)
            print(f"{fname}_rev:{revised_summary}")       
            if revised_summary is None:                
                error_list.append([idx, fname, summary])
            else:
                writer.writerow([fname, dialogue, revised_summary])
    if error_list:
        with open("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/add_data/final_data/full_data_12941_v3_log.txt", "a") as log_file:
            log_writer = csv.writer(log_file)
            log_writer.writerow(["idx", "fname", "summary"])
            log_writer.writerows(error_list)