# https://huggingface.co/upstage/SOLAR-10.7B-Instruct-v1.0
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Upstage/SOLAR-10.7B-Instruct-v1.0")
model = AutoModelForCausalLM.from_pretrained(
    "Upstage/SOLAR-10.7B-Instruct-v1.0",
    device_map="auto",
    torch_dtype=torch.float16,
)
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
#Person1#: 이봐요, 셜리! 점심 같이 먹을까요. . . 내가 쏠게요!
#Person2#: 와! 좋아요!
#Person1#: 사실 점심 먹자는 이유가 따로 있어요.
#Person2#: 오. . . 괜찮아요. . . 당신이 산다면 말이죠!
#Person1#: 고민하는 것이 있는데 당신의 의견을 듣고 싶어요.
#Person2#: 기꺼이 도와드리죠.
#Person1#: 잘 알다시피, 저는 대학에서 영문학을 전공했고 지금까지 잘 써먹었지만, 늘 대학원 진학을 하고 싶었어요. . . 어쩌면 박사학위까지!
#Person2#: 와! 학교에 돌아갈 생각만 해도 머리가 아파요.
#Person1#: 당신은 석사 학위를 갖고 있잖아요. . . 경력에 도움이 되지 않았나요?
#Person2#: 부정할 수 없는 사실이지만, 아직도 학비를 다 못 갚았어요.
#Person1#: 돈이 많이 드는 건 알지만, 제 평생의 꿈이었어요. 이름 뒤에 미치도록 박사 타이틀을 달고 싶었어요.
#Person2#: 그런데 박사학위를 따려면 10년 가까이 학교를 다녀야 해요. 그럴 돈 있어요? 버틸 수 있어요?
#Person1#: 그럴 돈은 없지만, 분명히 조건 좋은 학자금 대출을 받을 수 있을 거예요.
#Person2#: 박사학위를 따는 꿈과 몇 년의 학교 생활이라는 현실을 분리해서 생각해야 할 것 같아요. 그게 생각만큼 녹록하지 않아요.
#Person1#: 맞아요. . . 석사나 박사 학위로 무엇을 할지 계속 생각 중입니다. 언어를 사랑하지만 셰익스피어 전문가에게 고임금을 보장해주는 직업이 많지 않겠죠.
#Person2#: 그건 분명해요. 선택할 수 있는 유일한 직업은 대학원생들 가르치는 일일 수 있어요.\n\n
[요약]:\n
자신의 진로에 대해 조언을 얻고자 점심을 함께 하자고 합니다. 석사나 박사 학위를 따기 위해 대학원에 입학할지 고민하고 있습니다. 학비와 미래의 직업 선택을 고려해야 한다고 제안합니다.\n\n
[수정요약]:\n
"""        
conversation = [ {"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt1},
            {"role": "user", "content": assistant_prompt1}, {"role": "user", "content": user_prompt2},
            {"role": "user", "content": assistant_prompt2}, {"role": "user", "content": user_prompt3}]

prompt = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)

inputs = tokenizer(prompt, return_tensors="pt").to(model.device) 
outputs = model.generate(**inputs, use_cache=True, max_length=4096)
output_text = tokenizer.decode(outputs[0]) 
print(output_text)