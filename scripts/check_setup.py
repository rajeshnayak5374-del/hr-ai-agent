import sys

from google import genai
from google.genai import types
from pinecone import Pinecone

from hr_agent.config import ConfigError, get_settings


def scrub(text: str, secrets: list) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, '***')
    return text


def main() -> int:
    try:
        settings = get_settings()
    except ConfigError as exc:
        print(f'FAIL  settings - {exc}')
        return 1
    print('PASS  settings loaded')

    secrets = [settings.gemini_api_key, settings.pinecone_api_key]
    client = genai.Client(api_key=settings.gemini_api_key)
    pc = Pinecone(api_key=settings.pinecone_api_key)

    def check_model(model: str) -> str:
        reply = client.models.generate_content(
            model=model, contents='Reply with the single word: ok'
        )
        return f'replied {(reply.text or "").strip()[:20]!r}'

    def check_embedding() -> str:
        result = client.models.embed_content(
            model=settings.embedding_model,
            contents='python developer with FastAPI experience',
            config=types.EmbedContentConfig(output_dimensionality=settings.embedding_dim),
        )
        size = len(result.embeddings[0].values)
        if size != settings.embedding_dim:
            raise ValueError(f'got {size} numbers, expected {settings.embedding_dim}')
        return f'{size} dimensions'

    def check_index() -> str:
        name = settings.pinecone_index_name
        if not pc.has_index(name):
            raise ValueError(f'index {name} not found. Run: python -m scripts.create_index')
        info = pc.describe_index(name)
        if info.dimension != settings.embedding_dim:
            raise ValueError(f'index has {info.dimension} dims, config says {settings.embedding_dim}')
        return f'{name}: {info.dimension} dims, {info.metric}'

    checks = [
        (f'extraction model ({settings.extraction_model})', lambda: check_model(settings.extraction_model)),
        (f'skill-check model ({settings.skill_check_model})', lambda: check_model(settings.skill_check_model)),
        (f'embedding model ({settings.embedding_model})', check_embedding),
        ('pinecone index', check_index),
    ]

    failures = 0
    for label, run in checks:
        try:
            print(f'PASS  {label} - {run()}')
        except Exception as exc:
            failures += 1
            message = scrub(f'{type(exc).__name__}: {exc}', secrets)
            print(f'FAIL  {label} - {message}')

    print(f'\n{len(checks) - failures} of {len(checks)} service checks passed.')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())