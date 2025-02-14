from openai import OpenAI; import os, pandas as pd
file_name = (os.path.basename(__file__)); 
client = OpenAI(api_key="", base_url="https://api.upstage.ai/v1/solar")

# This system prompt will be used globally on the chat session.
system_prompt = {"role": "system",
    "content": "You are an expert in the field of dialogue summarization. Please summarize the following dialogue."}

model="solar-1-mini-chat"; chat_history = []; history_size = 10

while len(chat_history) < history_size:
    user_prompt = input("User: ")
    chat_history.append({  "role": "user",  "content": user_prompt })
 
    # Step 2: Use the chat history to generate the chatbot's response.
    messages = [system_prompt] + chat_history
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        stream=True,
    )
    
    # Step 3: Output the Solar response chunks.
    print("SOLAR: ", end="")
    solar_response = ""
    for chunk in stream:
        response_content = chunk.choices[0].delta.content
        if response_content is not None:
            solar_response += response_content
            print(response_content, end="")
    print() # Finish response output.
 
    # Step 4: Append the Solar response to the chat history.
    chat_history.append({
        "role": "assistant",
        "content": solar_response
    })
 
    # Step 5: Ensure the chat history doesn't exceed the size limit.
    chat_history = chat_history[:history_size]