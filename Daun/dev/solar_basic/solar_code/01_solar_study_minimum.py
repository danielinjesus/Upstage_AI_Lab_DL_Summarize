from rouge import Rouge
from openai import OpenAI
import os, pandas as pd
file_name = (os.path.basename(__file__))
UPSTAGE_API_KEY = ""
client = OpenAI(
    api_key=UPSTAGE_API_KEY,
    base_url="https://api.upstage.ai/v1/solar")
stream = client.chat.completions.create(
    model="solar-1-mini-chat",
    messages=[ {"role": "system", "content": "You are a expert in the field of dialogue summarization, summarize the given dialogue in a concise manner. Follow the user's instruction carefully and provide a summary that is relevant to the dialogue."},
                {"Summarization Guide": """
                 1. Read the provided sample dialogue and corresponding summary.\n
                 2. Read the dialogue carefully.\n
                 3. Following the sample's style of summary, provide a concise summary of the given dialogue.\n\n
                 sample_dialogue1:\n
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

sample_summary1:스미스씨가 건강검진을 받고 있고, 호킨스 의사는 매년 건강검진을 받는 것을 권장합니다. 호킨스 의사는 스미스씨가 담배를 끊는 데 도움이 될 수 있는 수업과 약물에 대한 정보를 제공할 것입니다.

    sample_dialogue2:
#Person1#: 안녕하세요, 파커 부인, 어떻게 지내셨나요?
#Person2#: 안녕하세요, 피터스 박사님. 잘 지냈습니다, 감사합니다. 리키와 함께 백신 접종을 위해 왔습니다.
#Person1#: 좋습니다. 백신 접종 기록을 보니, 리키는 이미 소아마비, 디프테리아, B형 간염 백신을 맞았군요. 그는 14개월이므로, 이제 A형 간염, 수두, 홍역 백신을 맞아야 합니다.
#Person2#: 풍진과 볼거리는 어떻게 되나요?
#Person1#: 지금은 이 백신들만 접종할 수 있고, 몇 주 후에 나머지를 접종할 수 있습니다.
#Person2#: 좋습니다. 박사님, 저도 디프테리아 예방접종이 필요할 것 같아요. 마지막으로 맞은 게 아마도 15년 전이었던 것 같아요!
#Person1#: 저희가 기록을 확인하고 간호사에게 부스터를 접종하도록 하겠습니다. 이제, 리키의 팔을 꽉 잡아주세요, 조금 찌릿할 수 있습니다.
sample_summary2: 파커 부인이 리키를 데리고 백신 접종을 하러 갔다. 피터스 박사는 기록을 확인한 후 리키에게 백신을 접종했다

    sample_dialogue3:
#Person1#: 실례합니다, 열쇠 한 묶음 보셨나요?
#Person2#: 어떤 종류의 열쇠인가요?
#Person1#: 5개의 열쇠와 작은 발 장식이 있어요.
#Person2#: 안타깝네요! 저는 보지 못했습니다.
#Person1#: 그럼, 찾는 데 도와주실 수 있나요? 제가 여기는 처음이라서요.
#Person2#: 물론입니다. 기꺼이 도와드리겠습니다. 사라진 열쇠를 찾는 데 도와드리겠습니다.
#Person1#: 정말 친절하시네요.
#Person2#: 별 말씀을요. 어, 찾았어요.
#Person1#: 오, 하느님 감사합니다! 어떻게 감사의 말씀을 드려야 할지 모르겠네요.
#Person2#: 천만에요."
sample_summary3: #Person1#은 열쇠 한 묶음을 찾고 있고, 그것을 찾기 위해 #Person2#에게 도움을 청하고 있습니다

                    
sample_dialogue4:       #Person1#: 안녕하세요, 오늘 하루 어떠셨어요? 
                        #Person2#: 요즘 숨쉬기가 좀 힘들어요.
                        #Person1#: 최근에 감기 같은 것에 걸리신 적이 있나요?
                        #Person2#: 아니요, 감기는 아니에요. 그냥 숨을 쉴 때마다 가슴이 무겁게 느껴져요.
                        #Person1#: 알고 있는 알레르기가 있나요?
                        #Person2#: 아니요, 알고 있는 알레르기는 없어요.
                        #Person1#: 이런 증상이 항상 나타나나요, 아니면 활동할 때 주로 나타나나요?
                        #Person2#: 운동을 할 때 많이 나타나요.
                        #Person1#: 저는 당신을 폐 전문의에게 보내서 천식에 대한 검사를 받게 할 거예요.
                        #Person2#: 도와주셔서 감사합니다, 의사 선생님.
sample_summary4: 
                """
                } ] )

for chunk in stream:
    if chunk.choices[0].delta.content is not None:
        print(chunk.choices[0].delta.content, end="")