from src.models import MinimalSource

source = MinimalSource(
    file_path="vllm/model.py",
    first_character_index=0,
    last_character_index=200
)

print(source.model_dump())