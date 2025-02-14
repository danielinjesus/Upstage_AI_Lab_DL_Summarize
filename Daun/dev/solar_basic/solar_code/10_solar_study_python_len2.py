from openai import OpenAI; import os, pandas as pd; from tqdm import tqdm

file_name = (os.path.basename(__file__))
train_df = pd.read_csv('/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/train.csv')
test_df = pd.read_csv('/data/ephemeral/home/baseline/data/test.csv')
result_folder = '/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/Daun/dev/solar_basic/solar_result'
client = OpenAI(api_key="", base_url="https://api.upstage.ai/v1/solar")

system_prompt = {"role": "system",
    "content": "You are an expert in the field of dialogue summarization. Please summarize the following dialogue. The length of the summary should be around 10 percentage of the dialogue."}
for dialogue in test_df['dialogue']:
    user_prompt = {"role": "user",
        "content": f"""
        Following the instructions below, summarize the given document.\n
        Instructions:\n
        1. The length of the summary must be 87 characters but can be more or less than 87 characters if necessary in summarizing succinctly.\n        
        2. Read the provided sample dialogue and corresponding summary.\n
        3. Read the dialogue carefully.\n
        4. Following the sample's style of summary, provide a concise summary of the given dialogue.\n\n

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
    {dialogue}
    
    Please provide the summary below:
    summary : 
    """
    }
    summary = []
    summary.append(client.chat.completions.create(
        model="solar-1-mini-chat",
        messages=[system_prompt, user_prompt]).choices[0].message.content)
test_df = test_df.drop(columns=['dialogue'])
test_df['summary'] = summary
test_df.to_csv(os.path.join(result_folder, f'{file_name}.csv'), index=False)

# chat_history = []
# chat_history.append({  "role": "user",  "content": user_prompt })
    # Step 2: Use the chat history to generate the chatbot's response.
    # messages = [system_prompt] + chat_history 
    # # Step 4: Append the Solar response to the chat history.
    # chat_history.append({
    #     "role": "assistant",
    #     "content": solar_response
    # })