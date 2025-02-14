import pandas as pd, os
DATA_PATH = "/data/ephemeral/home/upstageailab-nlp-summarization-nlp_s2/src/data"
train_df = pd.read_csv(os.path.join(DATA_PATH,'train.csv'))
summaries = train_df['summary']
summaries_combined = '\n'.join(summaries.astype(str))
# print(summaries_combined)

from tokenizers import Tokenizer
tokenizer = Tokenizer.from_pretrained("upstage/solar-1-mini-tokenizer")
 
# text = "Hi, how are you?"
enc = tokenizer.encode(summaries_combined)
print("Encoded input:")
print(enc)
 
inv_vocab = {v: k for k, v in tokenizer.get_vocab().items()}
tokens = [inv_vocab[token_id] for token_id in enc.ids]
print("Tokens:")
print(tokens)
 
number_of_tokens = len(enc.ids)
print("Number of tokens:", number_of_tokens)
 
# Truncate tokens
token_length_limit = 4000
truncated_text = tokenizer.decode(enc.ids[:4000])
print("Truncated text: ")
print(truncated_text)