import time
import tiktoken
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from es_client import get_es
from http_services import get_embedding, EmbeddingError


def num_tokens(text):
    encoding = tiktoken.get_encoding('cl100k_base')
    return len(encoding.encode(text))


def process_pdf(index_name, file_path):
    es = get_es()
    loader = PyMuPDFLoader(file_path)
    pages = loader.load()
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1024,
        chunk_overlap=100,
        length_function=num_tokens
    )
    chunks = splitter.split_documents(pages)
    
    batch = []
    for i, chunk in enumerate(chunks):
        batch.append(chunk)
        
        if len(batch) == 25 or i == len(chunks) - 1:
            try:
                embeddings = get_embedding([b.page_content for b in batch])
            except EmbeddingError:
                print('PDF processing cancelled by user')
                return
            
            for pc, embedding in zip(batch, embeddings):
                body = {
                    'text': pc.page_content,
                    'vector': embedding,
                }
                for _ in range(5):
                    try:
                        es.index(index=index_name, body=body)
                        break
                    except Exception as e:
                        print(f'Elasticsearch error: {str(e)}, retrying...')
                        time.sleep(1)
            batch = []
    
    print(f'PDF processed and indexed: {len(chunks)} chunks')

