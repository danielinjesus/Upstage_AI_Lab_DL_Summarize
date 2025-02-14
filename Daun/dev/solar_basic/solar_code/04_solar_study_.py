from openai import OpenAI; import os, pandas as pd

file_name = (os.path.basename(__file__))
train_df = pd.read_csv('/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/train.csv')
result_folder = '/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/Daun/dev/solar_basic'
client = OpenAI(api_key="", base_url="https://api.upstage.ai/v1/solar")

system_prompt = {"role": "system",
    "content": "You are an expert in the field of dialogue summarization. Please summarize the following dialogue. The length of the summary should be around 10 percentage of the dialogue."}
user_prompt = {
    "role": "user",
    "content": """
sample_dialogue: 
#Person1#: 안녕하세요, 스미스씨. 저는 호킨스 의사입니다. 오늘 왜 오셨나요? 
#Person2#: 건강검진을 받는 것이 좋을 것 같아서요. 
#Person1#: 그렇군요, 당신은 5년 동안 건강검진을 받지 않았습니다. 매년 받아야 합니다. 
#Person2#: 알고 있습니다. 하지만 아무 문제가 없다면 왜 의사를 만나러 가야 하나요? 
#Person1#: 심각한 질병을 피하는 가장 좋은 방법은 이를 조기에 발견하는 것입니다. 그러니 당신의 건강을 위해 최소한 매년 한 번은 오세요. 
#Person2#: 알겠습니다. 
#Person1#: 여기 보세요. 당신의 눈과 귀는 괜찮아 보입니다. 깊게 숨을 들이쉬세요. 스미스씨, 담배 피우시나요? 
#Person2#: 네. 
#Person1#: 당신도 알다시피, 담배는 폐암과 심장병의 주요 원인입니다. 정말로 끊으셔야 합니다. 
#Person2#: 수백 번 시도했지만, 습관을 버리는 것이 어렵습니다. 
#Person1#: 우리는 도움이 될 수 있는 수업과 약물들을 제공하고 있습니다. 나가기 전에 더 많은 정보를 드리겠습니다. 
#Person2#: 알겠습니다, 감사합니다, 의사선생님.

sample_summary: 
스미스씨가 건강검진을 받고 있고, 호킨스 의사는 매년 건강검진을 받는 것을 권장합니다. 호킨스 의사는 스미스씨가 담배를 끊는 데 도움이 될 수 있는 수업과 약물에 대한 정보를 제공할 것입니다.

dialogue to be summarized: 
#Person1#: 안녕하세요, 파커 부인, 어떻게 지내셨나요? 
#Person2#: 안녕하세요, 피터스 박사님. 잘 지냈습니다, 감사합니다. 리키와 함께 백신 접종을 위해 왔습니다. 
#Person1#: 좋습니다. 백신 접종 기록을 보니, 리키는 이미 소아마비, 디프테리아, B형 간염 백신을 맞았군요. 
그는 14개월이므로, 이제 A형 간염, 수두, 홍역 백신을 맞아야 합니다. 
#Person2#: 풍진과 볼거리는 어떻게 되나요? 
#Person1#: 지금은 이 백신들만 접종할 수 있고, 몇 주 후에 나머지를 접종할 수 있습니다. 
#Person2#: 좋습니다. 박사님, 저도 디프테리아 예방접종이 필요할 것 같아요. 
마지막으로 맞은 게 아마도 15년 전이었던 것 같아요! 
#Person1#: 저희가 기록을 확인하고 간호사에게 부스터를 접종하도록 하겠습니다. 
이제, 리키의 팔을 꽉 잡아주세요, 조금 찌릿할 수 있습니다.
"""
}

chat_history = []
prompt = [system_prompt, user_prompt]
summary = client.chat.completions.create(
    model="solar-1-mini-chat",
    messages=prompt)
print(summary.choices[0].message.content)

# chat_history.append({  "role": "user",  "content": user_prompt })
     # Step 2: Use the chat history to generate the chatbot's response.

    # messages = [system_prompt] + chat_history 
    # # Step 4: Append the Solar response to the chat history.
    # chat_history.append({
    #     "role": "assistant",
    #     "content": solar_response
    # }) 