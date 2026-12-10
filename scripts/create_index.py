from pinecone import Pinecone, ServerlessSpec

from hr_agent.config import get_settings


def main() -> None:
    settings = get_settings()
    pc = Pinecone(api_key=settings.pinecone_api_key)
    name = settings.pinecone_index_name

    if pc.has_index(name):
        info = pc.describe_index(name)
        if info.dimension != settings.embedding_dim:
            raise SystemExit(
                f'Index {name} exists with dimension {info.dimension}, '
                f'but config says {settings.embedding_dim}. '
                f'Change PINECONE_INDEX_NAME or delete the old index in the Pinecone console.'
            )
        print(f'Index {name} already exists ({info.dimension} dims, {info.metric}). Nothing to do.')
        return

    print(f'Creating index {name} ...')
    pc.create_index(
        name=name,
        dimension=settings.embedding_dim,
        metric='cosine',
        spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
    )
    info = pc.describe_index(name)
    print(f'Created {name}: {info.dimension} dims, {info.metric}.')


if __name__ == '__main__':
    main()