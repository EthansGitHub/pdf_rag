import requests
from config import EMBEDDING_URL, RERANK_URL


class EmbeddingError(Exception):
    pass


class RerankError(Exception):
    pass


def get_embedding(texts):
    headers = {"Content-Type": "application/json"}
    data = {"texts": texts}
    
    while True:
        try:
            response = requests.post(EMBEDDING_URL, headers=headers, json=data)
            if response.status_code != 200:
                print(f'Could not connect to EMBEDDING_URL (status {response.status_code}). Please check the connection.')
                retry = input('Retry? (y/n): ').strip().lower()
                if retry != 'y':
                    raise EmbeddingError('User cancelled embedding request')
                continue
            
            result = response.json()
            return result['data']['text_vectors']
        except requests.exceptions.RequestException as e:
            print(f'Could not connect to EMBEDDING_URL: {e}')
            retry = input('Retry? (y/n): ').strip().lower()
            if retry != 'y':
                raise EmbeddingError('User cancelled embedding request')
        except (KeyError, ValueError) as e:
            print(f'Invalid response format from EMBEDDING_URL: {e}')
            retry = input('Retry? (y/n): ').strip().lower()
            if retry != 'y':
                raise EmbeddingError('User cancelled embedding request')


def rerank(query, result_doc):
    headers = {"Content-Type": "application/json"}
    data = {"query": query, "documents": [doc['text'] for doc in result_doc]}
    
    while True:
        try:
            response = requests.post(RERANK_URL, headers=headers, json=data)
            if response.status_code != 200:
                print(f'Could not connect to RERANK_URL (status {response.status_code}). Please check the connection.')
                retry = input('Retry? (y/n): ').strip().lower()
                if retry != 'y':
                    raise RerankError('User cancelled rerank request')
                continue
            
            res = response.json()
            if res and 'scores' in res and len(res['scores']) == len(result_doc):
                for doc, score in zip(result_doc, res['scores']):
                    doc['score'] = score
                result_doc.sort(key=lambda x: x['score'], reverse=True)
            return result_doc
        except requests.exceptions.RequestException as e:
            print(f'Could not connect to RERANK_URL: {e}')
            retry = input('Retry? (y/n): ').strip().lower()
            if retry != 'y':
                raise RerankError('User cancelled rerank request')
        except (KeyError, ValueError) as e:
            print(f'Invalid response format from RERANK_URL: {e}')
            retry = input('Retry? (y/n): ').strip().lower()
            if retry != 'y':
                raise RerankError('User cancelled rerank request')

