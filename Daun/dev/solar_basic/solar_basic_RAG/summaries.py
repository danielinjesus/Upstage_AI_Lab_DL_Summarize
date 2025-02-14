import pandas as pd, os
DATA_PATH = "/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data"
train_df = pd.read_csv(os.path.join(DATA_PATH,'train.csv'))
summaries = train_df['summary'][:10]
summaries_combined = '\n'.join(summaries.astype(str))
print(summaries_combined)

train_df[['fname', 'summary']].to_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/Daun/dev/solar_basic/solar_basic_RAG/result/train_result.csv", index=False, encoding='utf-8-sig')
