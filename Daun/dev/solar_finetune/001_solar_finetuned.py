# https://huggingface.co/upstage/SOLAR-10.7B-Instruct-v1.0
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Upstage/SOLAR-10.7B-Instruct-v1.0")
model = AutoModelForCausalLM.from_pretrained(
    "Upstage/SOLAR-10.7B-Instruct-v1.0",
    device_map="auto",
    torch_dtype=torch.float16,
)

conversation = [ {'role': 'user', 'content': 'what is the 37th president of the united states?'} ] 
conversation = [ {'role': 'user', 'content': 'what is the 37th president of the united states?'} ] 

[ {"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt1},
            {"role": "user", "content": assistant_prompt1}, {"role": "user", "content": user_prompt2},
            {"role": "user", "content": assistant_prompt2}, {"role": "user", "content": user_prompt3}]

prompt = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)

inputs = tokenizer(prompt, return_tensors="pt").to(model.device) 
outputs = model.generate(**inputs, use_cache=True, max_length=4096)
output_text = tokenizer.decode(outputs[0]) 
print(output_text)