# %%
import pandas as pd 
train_df = pd.read_csv('/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/train.csv')
val_df = pd.read_csv('/data/ephemeral/home/baseline/data/dev.csv')
summary[train_summary] = train_df['summary']
summary[val_summary] = val_df['summary']

# %%
print(len("#Person2#와 후 씨는 독일 맥주 두 병과 소고기 스테이크 두 개를 주문했다."))
      # %%