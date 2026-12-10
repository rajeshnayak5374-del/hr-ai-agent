import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

from dotenv import load_dotenv


class ConfigError(Exception):
    """Raised when a required setting is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    pinecone_api_key: str
    extraction_model: str
    skill_check_model: str
    pinecone_index_name: str = 'hr-resumes'
    pinecone_namespace: str = 'dev'
    pinecone_cloud: str = 'aws'
    pinecone_region: str = 'us-east-1'
    embedding_model: str = 'gemini-embedding-001'
    embedding_dim: int = 3072


REQUIRED = ('GEMINI_API_KEY', 'PINECONE_API_KEY', 'EXTRACTION_MODEL', 'SKILL_CHECK_MODEL')
ALLOWED_DIMS = {'gemini-embedding-001': (768, 1536, 3072)}


def load_settings(env: Optional[dict] = None) -> Settings:
    if env is None:
        load_dotenv()
        env = dict(os.environ)

    missing = [key for key in REQUIRED if not env.get(key, '').strip()]
    if missing:
        raise ConfigError(
            f"Missing required settings: {', '.join(missing)}. "
            f"Copy .env.example to .env and fill them in."
        )

    model = env.get('EMBEDDING_MODEL', 'gemini-embedding-001')
    try:
        dim = int(env.get('EMBEDDING_DIM', 3072))
    except ValueError:
        raise ConfigError('EMBEDDING_DIM must be a whole number.')
    allowed = ALLOWED_DIMS.get(model)
    if allowed and dim not in allowed:
        raise ConfigError(
            f'{model} supports {allowed} dimensions, but EMBEDDING_DIM is {dim}.'
        )

    return Settings(
        gemini_api_key=env['GEMINI_API_KEY'].strip(),
        pinecone_api_key=env['PINECONE_API_KEY'].strip(),
        extraction_model=env['EXTRACTION_MODEL'].strip(),
        skill_check_model=env['SKILL_CHECK_MODEL'].strip(),
        pinecone_index_name=env.get('PINECONE_INDEX_NAME', 'hr-resumes'),
        pinecone_namespace=env.get('PINECONE_NAMESPACE', 'dev'),
        pinecone_cloud=env.get('PINECONE_CLOUD', 'aws'),
        pinecone_region=env.get('PINECONE_REGION', 'us-east-1'),
        embedding_model=model,
        embedding_dim=dim,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()