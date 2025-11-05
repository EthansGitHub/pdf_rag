import jieba
from concurrent.futures import ThreadPoolExecutor
from es_client import get_es
from http_services import get_embedding, rerank, RerankError
from openai_client import rag_fusion, query_decomposition, generate_answer
from config import DEBUG


IGNORED_WORDS = {
    "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一", "一个", "上", "也", "很",
    "到", "说", "要", "去", "你", "会", "着", "没有", "看", "与", "如何", "为", "得", "里", "后",
    "自己", "之", "过", "给", "然后", "那", "下", "能", "而", "来", "个", "这", "之间", "应该",
    "可以", "到", "由", "及", "对", "中", "会", "但", "年", "还", "并", "如果", "我们", "为了",
    "而且", "或者", "因为", "所以", "对于", "而言", "与否", "只是", "已经", "可能", "同时",
    "比如", "这样", "当然", "并且", "大家", "之后", "那么", "越", "虽然", "比", "还是", "只有",
    "现在", "应该", "由于", "尽管", "除了", "以外", "然而", "哪些", "这些", "所有", "并非",
    "例如", "尤其", "哪里", "那里", "何时", "多少", "以至", "以至于", "几乎", "已经", "仍然",
    "甚至", "更加", "无论", "不过", "不是", "从来", "何处", "到底", "尽管", "何况", "不会",
    "何以", "怎样", "为何", "此外", "其中", "怎么", "什么", "为什么", "是否",
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from", "has", "he", "her",
    "hers", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "me", "my", "no",
    "not", "of", "on", "or", "she", "than", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "to", "was", "were", "what", "when", "where", "which", "who",
    "will", "with", "would", "you", "your",
    "。", "？", "！", ".", "?", "!", "，", ",", " ", "", "\n", "\t", "\r",
}


def get_keywords(text):
    if not isinstance(text, str) or not text.strip():
        return []
    
    try:
        jieba.setLogLevel('WARNING')
        seg_list = jieba.cut_for_search(text)
        return [word for word in seg_list if word not in IGNORED_WORDS]
    except Exception as e:
        print(f'Keyword extraction error: {e}')
        return []


def _hybrid_search_base(query, embedding, index_name):
    es = get_es()
    keywords = get_keywords(query)
    
    keyword_query = {
        "bool": {
            "should": [
                {"match": {"text": {"query": keyword, "fuzziness": "AUTO"}}}
                for keyword in keywords
            ],
            "minimum_should_match": 1
        }
    }
    res_keyword = es.search(index=index_name, query=keyword_query)
    keyword_hits = [
        {
            'id': hit['_id'],
            'text': hit['_source'].get('text')
        }
        for hit in res_keyword['hits']['hits']
    ]
    
    vector_query = {
        "bool": {
            "must": [{"match_all": {}}],
            "should": [
                {
                    "script_score": {
                        "query": {"match_all": {}},
                        "script": {
                            "source": "cosineSimilarity(params.queryVector, 'vector') + 1.0",
                            "params": {"queryVector": embedding}
                        }
                    }
                }
            ]
        }
    }
    res_vector = es.search(index=index_name, query=vector_query)
    vector_hits = [
        {
            'id': hit['_id'],
            'text': hit['_source'].get('text')
        }
        for hit in res_vector['hits']['hits']
    ]
    
    seen_ids = set()
    results = []
    for hit in keyword_hits + vector_hits:
        if hit['id'] not in seen_ids:
            results.append(hit)
            seen_ids.add(hit['id'])
    
    return results


def hybrid_search(original_query, index_name):
    fusion_queries = rag_fusion(original_query)
    all_queries = [original_query] + fusion_queries
    
    with ThreadPoolExecutor(max_workers=3) as executor:
        decomposed_results = executor.map(query_decomposition, all_queries)
    
    all_decomposed_queries = []
    for decomposed in decomposed_results:
        all_decomposed_queries.extend(decomposed)
    
    if not all_decomposed_queries:
        return None
    
    embeddings = get_embedding(all_decomposed_queries)
    
    all_results = []
    seen_ids = set()
    for query, embedding in zip(all_decomposed_queries, embeddings):
        results = _hybrid_search_base(query, embedding, index_name)
        for result in results:
            if result['id'] not in seen_ids:
                all_results.append(result)
                seen_ids.add(result['id'])
    
    if not all_results:
        return None
    
    if DEBUG:
        print("\n" + "="*60)
        print("SEARCH RESULTS")
        print("="*60)
        print(f"Total results before taking top 10: {len(all_results)}")
        print("="*60 + "\n")
    
    try:
        reranked_results = rerank(original_query, all_results)
    except RerankError:
        print('Reranking cancelled by user')
        return None
    
    top_10 = reranked_results[:10]
    
    if DEBUG:
        print("\n" + "="*60)
        print("TOP 10 DOCUMENTS")
        print("="*60)
        for i, doc in enumerate(top_10, 1):
            print(f"{i}. {doc['text'][:200]}...")
        print("="*60 + "\n")
    
    answer = generate_answer(original_query, top_10)
    return answer

