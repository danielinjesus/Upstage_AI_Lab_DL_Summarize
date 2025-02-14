# %% 추론 길이 확인
import pandas as pd
df=pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/add_data/final_data/Seongji-48-7.csv")
df['summary_len']=df['summary'].apply(lambda x: len(x))
print(df['summary_len'].describe())
import matplotlib.pyplot as plt; import seaborn as sns
sns.histplot(df['summary_len'], kde=True, bins=30, alpha=0.6, color='blue')
plt.title('Daun - length'); plt.xlabel('length'); plt.ylabel('Frequency'); plt.show();
# print(datetime.now())

#%%
import pandas as pd; from datetime import datetime 
<<<<<<< HEAD
df = pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/add_data/final_data/Seongji-48-7.csv")
=======
<<<<<<< HEAD
# df = pd.read_csv("/data/ephemeral/home/baseline/data/dev.csv")
# df_infer = pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/Daun/result/02_solar_length21_output_solar.csv")
# %% 추론 버전 비율확인
df = pd.read_csv("/data/ephemeral/home/baseline/data/test.csv")
df_infer = pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/Daun/dev/solar_basic/solar_result/22_solar_study_python_len14.csv")
=======
df = pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/add_data/미용과건강.csv")
>>>>>>> c9ba5688f83b30ef4d71625944191a396e27f6b7
df['dialogue_len'] = df['dialogue'].apply(lambda x: len(x))
df['summary_len'] = df['summary'].apply(lambda x: len(x))
df['summary / dial'] = df['summary_len'] / df['dialogue_len']

import pandas as pd; from datetime import datetime 
# df = pd.read_csv("/data/ephemeral/home/baseline/data/dev.csv")
# df_infer = pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/Daun/result/02_solar_length21_output_solar.csv")
# %% 추론 버전 비율확인
df = pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/add_data/미용과건강.csv")
df_infer = pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/googletrans-translate/01_2025_01_24_17_42.csv")
>>>>>>> 77de863eaadb0c8f02cdf277dda90cfce2926250
df['summary'] = df_infer['summary']

# valid
# df = pd.read_csv("/data/ephemeral/home/baseline/data/dev.csv")
# print(df.head())

df['dialogue_len'] = df['dialogue'].apply(lambda x: len(x))
df['summary_len'] = df['summary'].apply(lambda x: len(x))
df['summary / dial'] = df['summary_len'] / df['dialogue_len']
# df.to_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/Daun/dev/dev_len.csv")
# print(df.head())
print(df["summary / dial"].describe())
import matplotlib.pyplot as plt
import seaborn as sns
sns.histplot(df["summary / dial"], kde=True, bins=30, alpha=0.6, color='blue')
plt.title('Daun - ratio')
plt.xlabel('Value')
plt.ylabel('Frequency')
plt.show()
print(datetime.now())
<<<<<<< HEAD

#%% 추론 결과 분석 : summary distribution
import pandas as pd; from datetime import datetime; import seaborn as sns; import matplotlib.pyplot as plt
df_test = pd.read_csv("/data/ephemeral/home/baseline/data/test.csv")
df = pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/Daun/dev/solar_basic/solar_basic_RAG/result/Seongji-48-7.csv")

=======
# %% 추론 길이 확인
# df = pd.read_csv("/data/ephemeral/home/baseline/data/test.csv")
<<<<<<< HEAD
df = pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/Daun/dev/solar_basic/solar_result/22_solar_study_python_len14.csv")
=======
df = pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/add_data/미용과건강.csv")
>>>>>>> 77de863eaadb0c8f02cdf277dda90cfce2926250
# df['summary'] = df_infer['summary']
>>>>>>> c9ba5688f83b30ef4d71625944191a396e27f6b7
# df['dialogue_len'] = df['dialogue'].apply(lambda x: len(x))
df['summary_len'] = df['summary'].apply(lambda x: len(x))
# df['summary/dial'] = df['summary_len']/df['dialogue_len']
# print(df['dialogue_len'].describe())
print(df['summary_len'].describe())
<<<<<<< HEAD
# print(df['summary/dial'].describe())
=======
import matplotlib.pyplot as plt; import seaborn as sns
sns.histplot(df['summary_len'], kde=True, bins=30, alpha=0.6, color='blue')
plt.title('Daun - length')
plt.xlabel('length')
plt.ylabel('Frequency')
plt.show()
print(datetime.now())
#%% 요약길이 분포 : summary distribution
import pandas as pd; from datetime import datetime 
<<<<<<< HEAD
df = pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/Daun/dev/solar_basic/solar_result/07_solar_study_direction_shorter.py.csv")
=======
df = pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/add_data/미용과건강.csv")
>>>>>>> 77de863eaadb0c8f02cdf277dda90cfce2926250

df['dialogue_len'] = df['dialogue'].apply(lambda x: len(x))
df['summary_len'] = df['summary'].apply(lambda x: len(x))

print(df['dialogue_len'].describe())
print(df['summary_len'].describe())
>>>>>>> c9ba5688f83b30ef4d71625944191a396e27f6b7

# import matplotlib.pyplot as plt; import seaborn as sns
# sns.histplot(df['dialogue_len'], kde=True, bins=30, alpha=0.6, color='blue')
# plt.title('Train - Dialogue Length')
# plt.xlabel('length')
# plt.ylabel('Frequency')
# plt.show()

sns.histplot(df['summary_len'], kde=True, bins=30, alpha=0.6, color='blue')
plt.title('Train - Summary Length')
plt.xlabel('length')
plt.ylabel('Frequency')
plt.show()
print(datetime.now())

# %% train/dev 셋 csv 분석
import pandas as pd
df_lan = pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/Daun/dev/leng.csv")
df_interest = df_lan["summary / dial"]
print(df_lan["summary / dial"].info())
print(df_lan["summary / dial"].describe())

import matplotlib.pyplot as plt
import seaborn as sns
sns.histplot(df_interest, kde=True, bins=30, alpha=0.6, color='blue')
plt.title('train_Distribution')
plt.xlabel('Value')
plt.ylabel('Frequency')
plt.show()

# %%
df_interest_4 = df[df["summary / dial"] > 0.4]
print(df_interest_4)
print(len(df_interest_4))
print(df_interest_4)
# %%

# %%
import pandas as pd; import matplotlib.pyplot as plt; import seaborn as sns
test_result = pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/Daun/dev/leng.csv")
test_result['summary_len'] = test_result['summary'].apply(lambda x: len(x))
sns.histplot(test_result['summary_len'], kde=True, bins=30, alpha=0.6, color='blue')
plt.title('Daun - length'); plt.xlabel('length'); plt.ylabel('Frequency'); plt.show()
# %%
