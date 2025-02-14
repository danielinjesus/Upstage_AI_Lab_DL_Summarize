# %%
from multiprocessing import Pool, cpu_count; import time
import googletrans; translator = googletrans.Translator(); import pandas as pd; from datetime import datetime
en = pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/train_dh_v2.csv"); print(en.columns)
now = datetime.now(); formatted_time = now.strftime("%Y_%m_%d_%H_%M")
def trans(eng):
    try:
        en2ko_dialogue = translator.translate(eng.dialogue, src="ko", dest="en")
        en2ko_summary = translator.translate(eng.summary, src="ko", dest="en")     
        print(en2ko_dialogue)   
        print(en2ko_summary)
        return [eng.fname, en2ko_dialogue, en2ko_summary]
    except Exception as e:   
        print("error :", e)         
        return [eng.fname, None, None]
if __name__ == "__main__":
    with Pool(processes=cpu_count()) as pool:
        results_list=[]
        for _, eng in en.iterrows():
            results_list.append(trans(eng))
            en2ko_df = pd.DataFrame(results_list, columns=["fname", "dialogue", "summary"])
            en2ko_df.to_csv(f"/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/googletrans-translate/02_train_{formatted_time}.csv", index=False, encoding="utf-8-sig")