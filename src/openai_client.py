import os
import json
import time
from openai import OpenAI
from config import DEBUG


_client = None


def get_openai_client():
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=os.getenv('OPENAI_API_KEY'),
            timeout=30.0,
            max_retries=1
        )
    return _client


def rag_fusion(query):
    if DEBUG:
        start_time = time.time()
    prompt = f'''Based on the user's query, rewrite it into 2 different queries. These rewritten queries should cover different aspects or angles of the original query as much as possible to obtain more comprehensive information. Ensure that each rewritten query remains relevant to the original query and differs in content. The output queries should be in the same language as the original query.

Output in JSON format:
{{
    "rag_fusion":["query1","query2"]
}}

Original query: {query}
'''
    
    try:
        response = get_openai_client().chat.completions.create(
            model="gpt-5-nano",
            messages=[
                {"role": "system", "content": "You are an intelligent AI assistant focused on rewriting user queries and outputting in JSON format."},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"},
        )
        
        result = response.choices[0].message.content
        parsed_result = json.loads(result)
        fusion_result = parsed_result.get("rag_fusion", [])
        
        if DEBUG:
            elapsed = time.time() - start_time
            print("\n" + "="*60)
            print("RAG FUSION")
            print("="*60)
            print(f"Input query: {query}")
            print(f"Fusion queries ({len(fusion_result)}):")
            for i, fusion_query in enumerate(fusion_result, 1):
                print(f"  {i}. {fusion_query}")
            print(f"Time taken: {elapsed:.2f} seconds")
            print("="*60 + "\n")
        
        return fusion_result
        
    except Exception as e:
        print(f"Error calling OpenAI API for rag_fusion: {e}")
        return []


def query_decomposition(query):
    if DEBUG:
        start_time = time.time()
    prompt = f''' 
Goal: Analyze the user's question and determine whether it needs to be split into sub-questions to improve information retrieval accuracy. If splitting is needed, provide a list of sub-questions; if not, return the original question. Always output queries in the same language as the input query.

Instructions:
- User questions may be ambiguous or contain multiple concepts, making them difficult to answer directly.
- To improve the quality and relevance of knowledge base queries, evaluate whether the question should be decomposed into more specific sub-questions.
- Based on the complexity and breadth of the question, determine if splitting is needed:
  - If the question involves multiple aspects (e.g., comparing multiple entities, containing multiple independent steps), it should be split into sub-questions.
  - If the question is focused and clear, no splitting is needed.
- Output must be in JSON format. Output JSON directly, no explanations needed.

Output format:
{{
  "query": ["sub-question1", "sub-question2"...] 
}}  

Example 1
---
User question: "林冲、关羽、孙悟空的性格有什么不同？"
Reasoning: This question involves comparing multiple entities, requiring understanding of each entity's character separately.
Output:
{{
  "query": ["林冲的性格是什么？", "关羽的性格是什么？", "孙悟空的性格是什么？"]
}}

Example 2
---
User question: "哪些OpenAI的前在职员工成立了自己的公司？"
Reasoning: Answering requires first identifying former employees, then determining who founded companies, involving multiple steps.
Output:
{{
  "query": ["OpenAI的前在职员工有哪些？", "谁成立了自己的公司？"]
}}

Example 3
---
User question: "Find environmentally friendly electric cars with over 300 miles of range under $40,000."
Reasoning: The question contains multiple requirement conditions and should be split into specific sub-questions to improve retrieval accuracy.
Output:
{{
  "query": ["Which cars are environmentally friendly electric vehicles?", "Which electric vehicles have a range of over 300 miles?", "What electric vehicles are priced under $40,000?"]
}}

Example 4
---
User question: "如何设计一个智能家居系统并实时监控设备状态？"
Reasoning: The question contains two independent aspects (designing system and monitoring status) and should be split.
Output:
{{
  "query": ["如何设计一个智能家居系统？", "如何实时监控智能家居系统的设备状态？"]
}}

Example 5
---
User question: "Covid对经济的影响是什么？"
Reasoning: The question is focused and clear, no splitting needed.
Output:
{{
  "query": []
}}

Example 6
---
User question: "LangChain和LangGraph的区别是什么？"
Reasoning: This question involves comparison and can be split into individual definitions plus comparison to improve retrieval accuracy.
Output:
{{
  "query": ["LangChain是什么？", "LangGraph是什么？"]
}}

User question:
"{query}"
'''
    
    try:
        response = get_openai_client().chat.completions.create(
            model="gpt-5-nano",
            messages=[
                {"role": "system", "content": "You are an intelligent AI assistant focused on query decomposition and outputting in JSON format."},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"},
        )
        result = response.choices[0].message.content
        parsed_result = json.loads(result)
        final_result = parsed_result.get("query", [])
        
        if DEBUG:
            elapsed = time.time() - start_time
            print("\n" + "="*60)
            print("QUERY DECOMPOSITION")
            print("="*60)
            print(f"Input query: {query}")
            print(f"Decomposed queries ({len(final_result)}):")
            for i, sub_query in enumerate(final_result, 1):
                print(f"  {i}. {sub_query}")
            print(f"Time taken: {elapsed:.2f} seconds")
            print("="*60 + "\n")
        
        return final_result
    except Exception as e:
        print(f"Error calling OpenAI API for query_decomposition: {e}")
        return []


def generate_answer(query, documents):
    if DEBUG:
        start_time = time.time()
    context = "\n\n".join([f"Document {i+1}:\n{doc['text']}" for i, doc in enumerate(documents)])
    
    prompt = f'''Based on the following documents, please answer the user's question. Not all the documents are useful. No need to mention the answer is based on the documents. No need to provide references to the documents. If the answer cannot be found in the documents, please say so. Always output answers in the same language as the input question.

Documents:
{context}

Question: {query}

Answer:'''
    
    try:
        response = get_openai_client().chat.completions.create(
            model="gpt-5-nano",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that answers questions based on provided documents."},
                {"role": "user", "content": prompt}
            ]
        )
        
        answer = response.choices[0].message.content
        
        if DEBUG:
            elapsed = time.time() - start_time
            print("\n" + "="*60)
            print("ANSWER GENERATION")
            print("="*60)
            print(f"Question: {query}")
            print(f"Answer: {answer}")
            print(f"Time taken: {elapsed:.2f} seconds")
            print("="*60 + "\n")
        
        return answer
    except Exception as e:
        print(f"Error calling OpenAI API for answer generation: {e}")
        return "Error generating answer"
