from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # LLM
    llm_provider: str = "groq"
    llm_model_name: str
    llm_api_key: str
    llm_base_url: str

    # Embeddings and chunking
    embedding_model_name: str
    chunk_size: int = 800
    chunk_overlap: int = 150
    top_k: int = 4

    # Memory
    memory_type: str = "window"
    memory_window_size: int = 6

    # Paths
    vector_db_path: str
    collection_name: str
    documents_path: str
    chunks_output_path: str
    system_prompt_path: str
    chat_history_path: str


settings = Settings()