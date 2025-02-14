import pandas as pd
summary=pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/add_data/final_data/full_data_12941_v2.csv")
summary['hashtags'] = summary['dialogue'].str.findall(r'#(\w+)')
df = summary.explode('hashtags')
print(df['hashtags'].value_counts())