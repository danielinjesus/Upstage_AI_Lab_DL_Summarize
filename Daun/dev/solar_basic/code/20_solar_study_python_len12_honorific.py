from openai import OpenAI; import os, pandas as pd; from tqdm import tqdm
from datetime import datetime; import wandb; from pathlib import Path
import matplotlib.pyplot as plt; import seaborn as sns

test_df = pd.read_csv('/data/ephemeral/home/baseline/data/test.csv')
test_result = pd.DataFrame()
test_result['fname'] = test_df['fname']
result_folder = '/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/Daun/dev/solar_basic/solar_result'
client = OpenAI(api_key="", base_url="https://api.upstage.ai/v1/solar")

system_prompt = {
"role": "system",
    "content": """
    You are a highly capable LLM participating in a summarization competition. Your task is as follows: \n
    1. You will be provided with a sample dialogue and its corresponding summary.\n
    2. Analyze the relationship between the sample dialogue and the summary. Specifically, identify key patterns, themes, and strategies used in the summarization process (e.g., capturing the main points, removing redundancies, and simplifying language).\n
    3. You will then be given a different dialogue. Based on the patterns you identified, generate a concise and accurate summary of the new dialogue.\n """}
summary = []
for dialogue in test_df['dialogue']:
    dialogue = dialogue.replace('\n', ' ').strip()
    user_prompt = {"role": "user",
        "content": f"""
        Following the summarization instructions below, summarize the given document.\n\
            1. 구어체나 존대말을 사용하지 않고 문어체로 ~이다 형식으로 작성할 것.\n\        
sample_dialogue1: 
#Person1#: 오늘 저녁에 뭐 먹을 거야?
#Person2#: 뭐 요리 할 건데?
#Person1#: 아무것도 안 만들 거야.
#Person2#: 먹을 계획이라면, 만들어야지.
#Person1#: 뭘 요리해야 하지?
#Person2#: 뭘 먹고 싶은데?
#Person1#: 나는 치킨과 감자가 먹고 싶어.
#Person2#: 맛있겠는데.
#Person1#: 너 언제 만들 거야?
#Person2#: 나는 오늘 저녁에 요리할 계획이 없어.
#Person1#: 좋아, 내가 만들게.
#Person2#: 그럴 거란 걸 이미 알고 있었어.\n

sample_summary1: 
#Person2#는 오늘 저녁에 요리할 계획이 없으므로, #Person1#이 만들 것이다.\n

sample_dialogue2: 
#Person1#: 메뉴와 와인 리스트입니다. 
#Person2#: 후 씨, 무엇을 마시고 싶으신가요? 
#Person3#: 독일 맥주를 한 번 시도해 보고 싶습니다. 
#Person2#: 독일 맥주 두 병을 가져와 주세요. 
#Person1#: 네, 알겠습니다. 먹을 것은 어떠신가요? 
#Person2#: 이 식당의 특별한 음식은 무엇인가요? 
#Person1#: 우리는 특별한 소고기 스테이크, 돼지고기, 닭고기, 그리고 생선이 있습니다. 
#Person2#: 저는 소고기 스테이크를 좋아합니다, 두 개 주세요. 
#Person1#: 어떻게 조리하시겠습니까? 레어, 미디엄, 아니면 웰던? 
#Person2#: 저는 미디엄을 원합니다. 
#Person3#: 저도요.\n

sample_summary2: 
#Person2#와 후 씨는 독일 맥주 두 병과 소고기 스테이크 두 개를 주문했다.\n

sample_dialogue3:
#Person1#: 올해 일정이 어떻게 되나요? 
#Person2#: 꽤 바쁩니다. 올해는 많은 학점을 따야 해요. 
#Person1#: 전공이 무엇인가요? 
#Person2#: 저는 프랑스 문학을 전공하고 있어요. 
#Person1#: 아, 18세기 시에 대한 수업을 들어야 하지 않나요? 정말 어렵다고 들었어요. 그 수업을 듣는 학생들은 100페이지짜리 논문을써야 한다고 들었어요. 
#Person2#: 맞아요. 저희는 지난 주에 과제를 받았어요. 
#Person1#: 마감일은 언제인가요? 
#Person2#: 다음 주 월요일이요. 
#Person1#: 그 수업은 절대로 수강신청하지 않도록 상기시켜 주세요.\n

sample_summary3: 
#Person2#는 프랑스 문학을 전공하고 있고, 어려워 보이는 18세기 시에 대한 수업을 듣고 있다.\n
    dialogue to be summarized:\n
    {dialogue}\n\n
    Please provide the summary below:\n    
    """
    }
    summary.append(client.chat.completions.create(
        model="solar-1-mini-chat",
        messages=[system_prompt, user_prompt], temperature=0.2, top_p=0.3).choices[0].message.content.strip())

system_prompt_1 = {
"role": "system",
    "content": """
    You are a highly capable LLM participating in a summarization competition. Your task is as follows: \n
    You will be provided with a summary which is too long compared to the correct summary length.\n
         Try to revise the given contents to a length of 87 characters while keeping the core point and key words.\n """}
summary_1 = []
for summary_item in summary:
    user_prompt_1 = {"role": "user",
        "content": f"""
        Try to revise the given summary to a length of 87 characters while keeping the core point and key words.\n\
        
        # given contents: \n\
        {summary_item}
            """}
    summary_1.append(client.chat.completions.create(
         model="solar-1-mini-chat",
        messages=[system_prompt_1, user_prompt_1], temperature=0.2, top_p=0.3).choices[0].message.content.strip())

system_prompt_2 = {
"role": "system",
    "content": """
    You are a highly capable LLM participating in a summarization competition. Your task is as follows: \n
    You will be provided with a summary which is too long compared to the correct summary length.\n
         Try to revise the given contents to a length of 87 characters while keeping the core point and key words.\n """}
summary_2 = []
for summary_item in summary:
    user_prompt_2 = {"role": "user",
        "content": f"""
        Try to revise the given summary to a length of 87 characters while keeping the core point and key words.\n\        
        # given contents: \n\
        {summary_item}
        # given contents: \n\
            """}
    summary_2.append(client.chat.completions.create(
         model="solar-1-mini-chat",
        messages=[system_prompt_2, user_prompt_2], temperature=0.2, top_p=0.3).choices[0].message.content.strip())
    
system_prompt_3 = {
"role": "system",
   "content": """
    You are a highly capable LLM participating in a summarization competition. Your task is as follows: \n
    You will be provided with a summary which is too long compared to the correct summary length.\n
         Try to revise the given contents to a length of 87 characters while keeping the core point and key words.\n """}
summary_3 = []
for summary_item in summary:
    user_prompt_3 = {"role": "user",
       "content": f"""
        Try to revise the given summary to a length of 87 characters while keeping the core point and key words.\n\        
        # given contents: \n\
        {summary_item}
        # given contents: \n\
            """}
    summary_3.append(client.chat.completions.create(
         model="solar-1-mini-chat",
        messages=[system_prompt_3, user_prompt_3], temperature=0.2, top_p=0.3).choices[0].message.content.strip())

file_name = os.path.splitext(os.path.basename(__file__))[0]            
test_result['summary']  = summary_3
test_result.to_csv(os.path.join(result_folder, f'{file_name}.csv'), index=False)

formatted_time = datetime.now().strftime("%m%d_%H%M")
file_name = os.path.splitext(os.path.basename(__file__))[0]
wandb_dir="/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/wandb"

wandb.init(
    project="NLP_Daun",
    name=f"DAUN_solar_{formatted_time}_{file_name}",
    dir=wandb_dir,
    config={    
        "py_file_name": file_name,        
    }
)

test_result['summary_len'] = test_result['summary'].apply(lambda x: len(x))

sns.histplot(test_result['summary_len'], kde=True, bins=30, alpha=0.6, color='blue')
plt.title('Daun - length'); plt.xlabel('length'); plt.ylabel('Frequency')

wandb.log({"len 길이 통계": test_result['summary_len'].describe(), "길이_그래프": wandb.Image(plt)})
wandb.finish()

# chat_history = []
# chat_history.append({  "role": "user",  "content": user_prompt })
    # Step 2: Use the chat history to generate the chatbot's response.
    # messages = [system_prompt] + chat_history 
    # # Step 4: Append the Solar response to the chat history.
    # chat_history.append({
    #     "role": "assistant",
    #     "content": solar_response
    # })