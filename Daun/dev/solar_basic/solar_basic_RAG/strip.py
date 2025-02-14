import pandas as pd
seongji = pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/Daun/dev/solar_basic/solar_basic_RAG/result/train_topic.csv")
summary_revised = []
for summary in seongji['summary']:
    summary = summary.replace('\n', ' ').strip()
    summary_revised.append(summary)

seongji_revised = pd.DataFrame( {
    "fname" : seongji['fname'],
    "summary" : summary_revised
})

seongji_revised.to_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/Daun/dev/solar_basic/solar_basic_RAG/result/topic_striped.csv")

# 다언 3900 - 5200 topic
# %%
import pandas as pd
topic = pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/Daun/dev/solar_basic/solar_basic_RAG/result/train_topic.csv")
topic_revised = []
for topic in topic['topic']:
    topic2 = topic.replace('\n', ' ').strip()
    topic_revised.append(topic2)

topic_revised = pd.DataFrame( {
    "topic" : topic_revised
})

topic_revised.to_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/Daun/dev/solar_basic/solar_basic_RAG/result/topic_revised.csv")
# %%