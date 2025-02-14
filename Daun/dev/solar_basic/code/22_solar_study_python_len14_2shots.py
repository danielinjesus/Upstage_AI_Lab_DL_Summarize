from openai import OpenAI; import os, pandas as pd; from tqdm import tqdm
from datetime import datetime; import wandb; from pathlib import Path
import matplotlib.pyplot as plt; import seaborn as sns; import os
from dotenv import load_dotenv; load_dotenv();
test_df = pd.read_csv('/data/ephemeral/home/baseline/data/test.csv')
test_result = pd.DataFrame()
test_result['fname'] = test_df['fname']
result_folder = '/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/Daun/dev/solar_basic/solar_result'
client = OpenAI(api_key=os.getenv("upstage"), base_url="https://api.upstage.ai/v1/solar")

system_prompt0 = {
"role": "system",
    "content": """
    You are a highly capable LLM participating in a summarization competition. Your task is as follows: \n
    1. You will be provided with a sample dialogue and its corresponding summary.\n
    2. Analyze the relationship between the sample dialogue and the summary. Specifically, identify key patterns, themes, and strategies used in the summarization process (e.g., capturing the main points, removing redundancies, and simplifying language).\n
    3. You will then be given a different dialogue. Based on the patterns you identified, generate a concise and accurate summary of the new dialogue.\n """}

summary_final = []
for dialogue in test_df['dialogue']:
    dialogue = dialogue.replace('\n', ' ').strip()
    chat_history = []; chat_history.append(system_prompt0)
    user_prompt0 = {"role": "user",
        "content": f""" 
        instructions: The following special words should not be changed if they are used in summarization \n
        
        '#Person1#', '#Person2#', '#Person3#', '#Person4#', '#Person5#', '#Person6#', '#Person7#', '#Email#', '#DateOfBirth#', '#CarNumber#', '#CardNumber#', '#PassportNumber#', '#SSN#', '#PhoneNumber#', '#Address#'\n
        
    sample_dialogue1:\n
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
    #Person2#: 그럴 거란 걸 이미 알고 있었어.\n

    sample_summary1:\n
    #Person2#는 오늘 저녁에 요리할 계획이 없으므로, #Person1#이 만들 것이다.\n

    sample_dialogue2:\n
    #Person1#: 올해 일정이 어떻게 되나요?\n
    #Person2#: 꽤 바쁩니다. 올해는 많은 학점을 따야 해요.\n
    #Person1#: 전공이 무엇인가요?\n 
    #Person2#: 저는 프랑스 문학을 전공하고 있어요.\n
    #Person1#: 아, 18세기 시에 대한 수업을 들어야 하지 않나요? 정말 어렵다고 들었어요. 그 수업을 듣는 학생들은 100페이지짜리 논문을써야 한다고 들었어요.\n
    #Person2#: 맞아요. 저희는 지난 주에 과제를 받았어요.\n
    #Person1#: 마감일은 언제인가요?\n 
    #Person2#: 다음 주 월요일이요.\n 
    #Person1#: 그 수업은 절대로 수강신청하지 않도록 상기시켜 주세요.\n

    sample_summary2:\n 
    #Person2#는 프랑스 문학을 전공하고 있고, 어려워 보이는 18세기 시에 대한 수업을 듣고 있다.\n

    dialogue to be summarized:\n
    {dialogue}\n\n
    Please provide the summary below:\n    
    """}
    chat_history.append(user_prompt0)    
    summary0 = client.chat.completions.create(
        model="solar-pro",
        messages=chat_history, temperature=0.5, top_p=0.7).choices[0].message.content.strip()
    
    print(f"summary0 : {summary0}")
    
    assistant_propmt0 = {
        "role":"assistant",
        "content": summary0   }    
    
    user_prompt1 = {
    "role": "user",
    "content": f"""
방금 네가 한 요약을 87 character 정도가 되도록 요약하면서도 핵심 키워드와 주제는 들어가도록 변경하라.

# 네가 한 요약:
{summary0}

# 너의 개선된 요약:
"""}
    
    chat_history.append(assistant_propmt0)
    chat_history.append(user_prompt1)    
    # print(f"chat_history: {chat_history}")
    
    summary1 = client.chat.completions.create(
         model="solar-pro",
        messages=chat_history, temperature=0.5, top_p=0.7).choices[0].message.content.strip()
    
    print(f"summary1 : {summary1}")
    
    assistant_propmt1 = {
    "role":"assistant", "content": summary1  }    

    user_prompt2 = {"role": "user",
                "content": f"""
                     # [대화를 1인칭이나 2인칭 관점에서가 아니라 제 3자의 관점에서 요약한다.]\n
                     
                    # your summary: \n\
                    {summary1}\n\
                        
                    # your revised summary: \n\
                        """}
    chat_history.append(assistant_propmt1)
    chat_history.append(user_prompt2)
    
    summary2 = client.chat.completions.create(
         model="solar-pro",
        messages=chat_history, temperature=0.5, top_p=0.7).choices[0].message.content.strip()
    
    print(f"summary2 : {summary2}") 
    
    assistant_propmt2 = {
    "role":"assistant", "content": summary2 }  
    
    user_prompt3 = {
        "role": "user",
        "content": f"""
        평서문의 선언적 스타일로 문장이 마무리 되도록 너의 요약을 개선하라 ('~이다').
        요약:
        {summary2}
        
        선언적 문장 예시:
        - "그는 매우 바쁜 하루를 보냈다."
        - "이 영화는 최고의 흥행작 중 하나이다."
        
        개선된 요약:
        """
    }    
    chat_history.append(assistant_propmt2)
    chat_history.append(user_prompt3)
    
    summary3 = client.chat.completions.create(
         model="solar-pro",
        messages=chat_history, temperature=0.5, top_p=0.7).choices[0].message.content.strip()
    
    print(f"summary3 : {summary3}")
    
    summary_final.append(summary3)

formatted_time = datetime.now().strftime("%m%d_%H%M")
file_name = os.path.splitext(os.path.basename(__file__))[0]            
test_result['summary']  = summary_final
test_result.to_csv(os.path.join(result_folder, f'{file_name}_{formatted_time}.csv'), index=False)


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
plt.title('Daun - length'); plt.xlabel('length'); plt.ylabel('Frequency');
wandb.log({"len 길이 통계": test_result['summary_len'].describe(), "길이_그래프": wandb.Image(plt)})
plt.close(); wandb.finish()

# chat_history = []
# chat_history.append({  "role": "user",  "content": user_prompt })
    # Step 2: Use the chat history to generate the chatbot's response.
    # messages = [system_prompt] + chat_history 
    # # Step 4: Append the Solar response to the chat history.
    # chat_history.append({
    #     "role": "assistant",
    #     "content": solar_response
    # })