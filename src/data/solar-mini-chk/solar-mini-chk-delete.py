# %% 3버전 data csv 불러오기
import pandas as pd
train_df = pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/train_dh_v3.csv")
print(train_df.columns) # 'fname', 'dialogue', 'summary', 'topic'
print(train_df.shape) # (12441-197 = 12244 , 4) 
# data2버전 중 solar-groundness check에서 notGrounded로 분류된 197개 행제거
# %% solar-mini가 판별한 잘못요약들
import pandas as pd
solar_df = pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/solar-mini-chk/solar-mini-chk.csv")
solar_df.columns=['fname','dialogue', 'summary']
print(solar_df)
print("columns : ", solar_df.columns)
print(solar_df.shape)      # (315, 3, 'fname', 'dialogue', 'summary')
df_unique = solar_df.drop_duplicates()
print(df_unique.shape) # 중복된 15개 제거하고 남은 300개가 solar-mini가 판별함
# %% Solar가 판별한 300개의 fname을 list로
solar_mini_chk_list = df_unique['fname'].tolist()
print(solar_mini_chk_list)
print(len(solar_mini_chk_list))
# %% data3버전 12244개중 solar-mini가 chk한 300개 제외하여 11944를 data4버전으로로
train_solar_chk = train_df[~train_df['fname'].isin(solar_mini_chk_list)]
print(train_solar_chk.shape) # 12244-300=11944 , 4) 
train_solar_chk.to_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/train_dh_v4.csv", index=False, encoding="UTF-8-sig")