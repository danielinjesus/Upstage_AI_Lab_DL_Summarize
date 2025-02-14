# %%
import pandas as pd; from tqdm import tqdm;
key="시사교육"
df = pd.read_json(f"/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/add_data/{key}.json")
print(len(df))
full_set=[]; idx = 450000
replacements = { "#@계정#" : '#Email#',
    "#@전번#" : '#PhoneNumber#',
    "#@주소#" : '#Address#',
    "#@금융#" : '#CardNumber#'   }
for one in tqdm(df['data'], total=len(df['data'])):
    dial_set=[];
    for utter in one['body']['dialogue']:
        person = f"#Person{utter['participantID'][-1]}#: "
        speak = utter['utterance']
        combine = f"{person}{speak}\n"        
        dial_set.append(combine)        
    dialogue="".join(dial_set); summary = one['body']['summary']; topic=one['header']['dialogueInfo']['topic']   
     
    for old, new in replacements.items():
        dialogue = dialogue.replace(old, new)
        summary = summary.replace(old, new)    
        
    full_set.append([f"train_{idx}", dialogue, summary, topic])
    idx+=1    
perfect_df = pd.DataFrame(full_set, columns=["fname", "dialogue", "summary", "topic"])

at_words_list=[]; at_words_fname_list=[]

at_words=[]; at_words_fname=[]
for _, row in perfect_df.iterrows():
    for word in row['dialogue'].split():
        if "@" in word:
            at_words.append(f"dialogue_{row['fname']}: {word}")
            at_words_fname.append(row['fname'])
    for word in row['summary'].split():
        if "@" in word:
            at_words.append(f"Summary_{row['fname']}: {word}")
            at_words_fname.append(row['fname'])
with open(f"/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/add_data/log_{key}.txt", "w", encoding="utf-8-sig") as log_file:
    for words in at_words:
        if words:  # 비어 있지 않은 경우만 기록
            log_file.write(words + "\n")
perfect_df2 = perfect_df[~perfect_df['fname'].isin(at_words_fname)]
print("지울거", len(set(at_words_fname)))
perfect_df2.to_csv(f"/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/add_data/{key}.csv", index=False, encoding="utf-8-sig")

# %%
import pandas as pd
abc = pd.read_csv(f"/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/add_data/{key}.csv")
print(len(abc))
# for row in perfect_df.iterrows():  <iterrows는 느리다>
#     for word in row['dialogue'].split():
#         if "@" in word:
#             print(f"dialogue_{row['fname']}: , {word}")
#     for word in row['summary'].split():
#         if "@" in word:
#             print(f"summary_{row['fname']}: , {word}")
    

# {'header': {'dialogueInfo': {'dialogueID': '8c255aec-ab3a-5a43-9a0f-8cf76e5f911c', 'numberOfParticipants': 2, 'numberOfUtterances': 9, 'numberOfTurns': 4, 'type': '일상 대화', 'topic': '미용과 건강'}, 'participantsInfo': [{'participantID': 'P01', 'gender': '여성', 'age': '20대', 'residentialProvince': '서울특별시'}, {'participantID': 'P02', 'gender': '여성', 'age': '20대', 'residentialProvince': '서울특별시'}]}, 'body': {'dialogue': [{'utteranceID': 'U1', 'turnID': 'T1', 'participantID': 'P01', 'date': '2019-06-16', 'time': '23:02:00', 'utterance': '아니 근데 설탕이랑'}, {'utteranceID': 'U2', 'turnID': 'T1', 'participantID': 'P01', 'date': '2019-06-16', 'time': '23:02:00', 'utterance': '정제탄수화물 안 먹고'}, {'utteranceID': 'U3', 'turnID': 'T1', 'participantID': 'P01', 'date': '2019-06-16', 'time': '23:02:00', 'utterance': '어떻게 살아가냐'}, {'utteranceID': 'U4', 'turnID': 'T2', 'participantID': 'P02', 'date': '2019-06-16', 'time': '23:03:00', 'utterance': '못삼ㅋ'}, {'utteranceID': 'U5', 'turnID': 'T2', 'participantID': 'P02', 'date': '2019-06-16', 'time': '23:03:00', 'utterance': '먹구 운동하는게 나아 사실'}, {'utteranceID': 'U6', 'turnID': 'T2', 'participantID': 'P02', 'date': '2019-06-16', 'time': '23:03:00', 'utterance': '평생 안먹을거 아니니까'}, {'utteranceID': 'U7', 'turnID': 'T3', 'participantID': 'P01', 'date': '2019-06-16', 'time': '23:06:00', 'utterance': '마쟈,,,'}, {'utteranceID': 'U8', 'turnID': 'T3', 'participantID': 'P01', 'date': '2019-06-16', 'time': '23:06:00', 'utterance': '운동은 하기 싫지만 ㅠㅠ'}, {'utteranceID': 'U9', 'turnID': 'T4', 'participantID': 'P02', 'date': '2019-06-16', 'time': '23:06:00', 'utterance': '내 말이ㅠ 맛있는거 먹으려면 해야돼'}], 'summary': '맛있는 거 먹으려면 운동을 해야 한다.'}}
# %%

# import pandas as pd
# d3 = pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/train_dh_v3.csv")
# d4 = pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/train_dh_v4.csv")
# print(d3.shape)
# print(d4.shape)
