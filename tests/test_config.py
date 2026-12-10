import dataclasses

import pytest

from hr_agent.config import ConfigError, load_settings

BASE = {
    'GEMINI_API_KEY': 'test-gemini',
    'PINECONE_API_KEY': 'test-pinecone',
    'EXTRACTION_MODEL': 'model-a',
    'SKILL_CHECK_MODEL': 'model-b',
}


def test_defaults_are_applied():
    settings = load_settings(dict(BASE))
    assert settings.embedding_dim == 3072
    assert settings.embedding_model == 'gemini-embedding-001'
    assert settings.pinecone_index_name == 'hr-resumes'
    assert settings.pinecone_namespace == 'dev'


def test_missing_key_raises():
    env = dict(BASE)
    del env['GEMINI_API_KEY']
    with pytest.raises(ConfigError):
        load_settings(env)


def test_all_missing_keys_are_named():
    with pytest.raises(ConfigError) as err:
        load_settings({})
    message = str(err.value)
    for key in ('GEMINI_API_KEY', 'PINECONE_API_KEY', 'EXTRACTION_MODEL', 'SKILL_CHECK_MODEL'):
        assert key in message


def test_wrong_dimension_rejected():
    env = dict(BASE)
    env['EMBEDDING_DIM'] = '1000'
    with pytest.raises(ConfigError) as err:
        load_settings(env)
    assert '3072' in str(err.value)


def test_settings_are_read_only():
    settings = load_settings(dict(BASE))
    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.embedding_dim = 1