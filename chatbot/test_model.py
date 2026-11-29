
from llama_cpp import Llama

model_path = "data/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"

print("Loading model...", flush=True)

llm = Llama(
    model_path=model_path,
    n_ctx=2048,
    n_threads=4,
    n_threads_batch=4,
    verbose=True
)

print("Model loaded!", flush=True)

result = llm.create_chat_completion(
    messages=[
        {"role": "user", "content": "Write Hello World in Python"}
    ],
    max_tokens=100
)

print(result["choices"][0]["message"]["content"])
