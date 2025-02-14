from rouge import Rouge
from openai import OpenAI
import os, pandas as pd

file_name = (os.path.basename(__file__))
UPSTAGE_API_KEY = ""
client = OpenAI(
    api_key=UPSTAGE_API_KEY,
    base_url="https://api.upstage.ai/v1/solar"
)

stream = client.chat.completions.create(
    model="solar-1-mini-chat",
    messages=[
        {"role": "system", "content": "You are an expert in the field of dialogue summarization, summarize the given dialogue in a concise manner. Follow the user's instruction carefully and provide a summary that is relevant to the dialogue."},
        {"role": "user", "content": """
        Summarization Guide:
        1. Read the provided sample dialogue and corresponding summary.
        2. Read the dialogue carefully.
        3. Following the sample's style of summary, provide a concise summary of the given dialogue.

        sample_dialogue1:
        #Person1#: 안녕하세요, 스미스씨. 저는 호킨스 의사입니다. 오늘 왜 오셨나요?
        #Person2#: 건강검진을 받는 것이 좋을 것 같아서요.
        #Person1#: 그렇군요, 당신은 5년 동안 건강검진을 받지 않았습니다. 매년 받아야 합니다.

        sample_dialogue2:
        #Person1#: 최근에 감기 같은 것에 걸리신 적이 있나요?
        #Person2#: 아니요, 감기는 아니에요. 그냥 숨을 쉴 때마다 가슴이 무겁게 느껴져요.
        #Person1#: 알고 있는 알레르기가 있나요?
        #Person2#: 아니요, 알고 있는 알레르기는 없어요.
        #Person1#: 이런 증상이 항상 나타나나요, 아니면 활동할 때 주로 나타나나요?
        #Person2#: 운동을 할 때 많이 나타나요.
        #Person1#: 저는 당신을 폐 전문의에게 보내서 천식에 대한 검사를 받게 할 거예요.
        #Person2#: 도와주셔서 감사합니다, 의사 선생님.
        sample_summary4: 
        """}
    ]
)

for chunk in stream:
    if chunk.choices[0].delta.content is not None:
        print(chunk.choices[0].delta.content, end="")