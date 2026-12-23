from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AGENT_", env_file=".env", extra="ignore")

    # "provider:model", as understood by langchain.chat_models.init_chat_model
    llm: str = "anthropic:claude-sonnet-5-6"
    tavily_api_key: str = ""  # web search is offered to the agent only when this is set
    max_model_calls: int = 10  # hard stop for one task
