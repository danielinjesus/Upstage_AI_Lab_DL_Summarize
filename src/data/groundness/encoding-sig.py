import pandas as pd
train_df = pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/train_dh_v2.csv")
train_df.to_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/groundness/train_dh_v2_UTF-8.csv", encoding='utf-8-sig', index=False)