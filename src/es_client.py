import os
import time
import warnings
from elasticsearch import Elasticsearch
from config import ES_URL

warnings.filterwarnings('ignore', message='.*this request accesses system indices.*')

_es_client = None


def get_es():
    global _es_client
    if _es_client is None:
        while True:
            try:
                _es_client = Elasticsearch(
                    [ES_URL],
                    basic_auth=(
                        os.getenv('ES_USERNAME', 'elastic'),
                        os.getenv('ES_PASSWORD')
                    )
                )
                return _es_client
            except Exception:
                print('ElasticSearch connection failed, retrying...')
                time.sleep(3)
    return _es_client


def create_index(index_name):
    es = get_es()
    mappings = {
        "properties": {
            "text": {"type": "text"},
            "vector": {
                "type": "dense_vector",
                "dims": 1024,
                "index": True,
                "similarity": "cosine"
            }
        }
    }
    try:
        es.indices.create(index=index_name, mappings=mappings)
        print(f'Index "{index_name}" created successfully')
    except Exception as e:
        print(f'Error creating index: {e}')


def delete_index(index_name):
    es = get_es()
    try:
        es.indices.delete(index=index_name)
        print(f'Index "{index_name}" deleted successfully')
    except Exception as e:
        print(f'Error deleting index: {e}')


def index_exists(index_name):
    es = get_es()
    try:
        return es.indices.exists(index=index_name)
    except Exception as e:
        print(f'Error checking index: {e}')
        return False


def index_is_empty(index_name):
    es = get_es()
    try:
        count = es.count(index=index_name)['count']
        return count == 0
    except Exception as e:
        print(f'Error checking index count: {e}')
        return True


def format_size(size_bytes):
    if size_bytes < 1024:
        return f"{size_bytes}B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.2f}kB"
    elif size_bytes < 1024 * 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.2f}MB"
    else:
        return f"{size_bytes / (1024 * 1024 * 1024):.2f}GB"


def list_indices():
    es = get_es()
    try:
        indices = es.indices.get_alias(index="*")
        user_indices = [idx for idx in indices if not idx.startswith('.')]
        
        if not user_indices:
            return []
        
        stats = es.indices.stats(index=','.join(user_indices))
        result = []
        
        for idx in user_indices:
            if idx in stats['indices']:
                size_bytes = stats['indices'][idx]['total']['store']['size_in_bytes']
                result.append({'name': idx, 'size': format_size(size_bytes)})
            else:
                result.append({'name': idx, 'size': '0B'})
        
        return result
    except Exception as e:
        print(f'Error listing indices: {e}')
        return []

