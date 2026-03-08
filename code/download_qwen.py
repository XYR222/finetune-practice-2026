from modelscope import snapshot_download

model_dir = snapshot_download(
    'Qwen/Qwen2.5-0.5B-Instruct',
    cache_dir='e:\\llm1\\models'
)
print(f"模型已下载到: {model_dir}")