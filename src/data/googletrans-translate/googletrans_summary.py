# %%
import googletrans; translator = googletrans.Translator(); import pandas as pd; from tqdm import tqdm; from datetime import datetime
eng = pd.read_csv("/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/output/bart_large_cnn_v2_eng.csv"); print(eng.columns)
# %%
now = datetime.now()
formatted_time = now.strftime("%Y_%m_%d_%H_%M")

en2ko_list=[]; failed_list=[]
for en in tqdm(eng.itertuples(), total=len(eng)):
    try:
        en2ko_item = translator.translate(en.summary, src="en", dest="ko")
        en2ko_list.append([en.fname, en2ko_item.text])            
    except Exception as e:   
        print("error :", e)         
        failed_list.append(en.fname)
en2ko_df = pd.DataFrame(en2ko_list, columns=["fname", "summary"])
en2ko_df.to_csv(f"/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/googletrans-translate/01_{formatted_time}.csv", index=False, encoding="utf-8-sig")
if failed_list:
    failed_df = pd.DataFrame(failed_list, columns=["fname"])
    failed_df.to_csv(f"/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data/googletrans-translate/01_error_{formatted_time}.csv", index=False, encoding="utf-8-sig")
    print("실패한 data 저장 완료")
