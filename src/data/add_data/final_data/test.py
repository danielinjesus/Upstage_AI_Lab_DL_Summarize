# %% 합치기
import pandas as pd
folder="/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/add_data/final_data"
df1=pd.read_csv(f"{folder}/full_data_12941_v2_1.csv")
df2=pd.read_csv(f"{folder}/full_data_12941_v2_2.csv")
df3=pd.read_csv(f"{folder}/full_data_12941_v2_3.csv")
df4=pd.concat([df1, df2, df3])

print(len(df4), len(df1), len(df2), len(df3), df4.columns)   
df4_0=df4[~(df4['summary'].fillna("abc").apply(len)>=15)]
print(df4_0)
df4_0.to_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/add_data/final_data/full_data_12941_v2_4.csv", encoding="utf-8-sig", index=False)
print(df4_0.columns)
df2_1=pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/add_data/final_data/full_data_12941_v2.csv")
print(df2_1.columns)
# %%
import pandas as pd
df=pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/add_data/final_data/train_dh_v3.csv")
print(len(df))
print(df[df['fname']=="train_11886"])
df=df[~(df['fname']=="train_11886")]
print(len(df))
df.to_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/add_data/final_data/train_dh_v3-1.csv", index=False, encoding="utf-8-sig")
# 12244 - 1 = 12243
# %% data 버전7만들기
import pandas as pd # 3버전에서 1줄 지운거
df=pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/add_data/final_data/train_dh_v3-1.csv")
df=df[['fname', 'dialogue', 'summary']]
print(df.columns)
# 1차 외부데이터에 발화자 토큰 추가한 것 중 80% 정도
df1=pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/add_data/final_data/full_data_12941_v2_4.csv")
df1=df1[['fname', 'dialogue', 'summary']]
print(df1.columns)
# 2차 외부데이터 좀 더 긴 길이로 추가함
df2=pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/add_data/final_data/full_data_12941_v3_1.csv.csv")
df2=df2[['fname', 'dialogue', 'summary']]
print(df2.columns); print(len(df2))

df0=pd.concat([df2, df1, df])
print(len(df0))

df0.to_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/add_data/final_data/train_dh_v7.csv", index=False, encoding="utf-8-sig")
# %%
test=pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/add_data/final_data/train_dh_v7.csv")
print(test.shape)
print(len(test))
# %%
print(df4['summary'].fillna(" ").apply(len).value_counts())  # 길이별로 데이터 개수 확인
# 조건에 맞는 행 개수 출력
condition = df4['summary'].fillna("").apply(len) < 15
print("조건에 맞는 행 개수:", condition.sum())

# 조건에 맞는 행 전체 출력
print("조건에 맞는 행 데이터:")
print(df4[condition])
# print("hi", (df4['summary'].fillna("").apply(len) < 15))  # 조건에 맞는 행 개수 출력
df

# %% NA + 짧은문자 row 추출
# print(df4['fname'].isnull().sum())
# print(len(df[df1['summary']<15]))

#%% NA를 0

# %% 아직 처리 안 한 행만 작업하기 위해, df 만들기
import pandas as pd
df=pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/add_data/final_data/full_data_12941_v2.csv")
df1=pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/add_data/final_data/full_data_12941_v2_1.csv")
df0=df[~df['fname'].isin(df1['fname'])]
print(len(df)); print(len(df1)); print(len(df0))
df0.sort_values(by='fname', inplace=True)


# %% 특정 값의 idx 가져오기
import pandas as pd
df=pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/add_data/final_data/full_data_12941_v2.csv")

idx=df.index[df['fname']=='train_129827'].tolist()
print(idx)
print(idx[0])
# %%
import pandas as pd; 

