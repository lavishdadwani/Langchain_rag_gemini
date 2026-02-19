import argparse
try:
    from langchain_chroma import Chroma 
except ImportError:
    from langchain_community.vectorstores import Chroma  
from langchain_huggingface import HuggingFaceEmbeddings  
from langchain_google_genai import ChatGoogleGenerativeAI 
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
import os

load_dotenv()

if not os.environ.get('GEMINI_API_KEY'):
    raise ValueError("GEMINI_API_KEY not found in environment variables. Please set it in your .env file.")

CHROMA_PATH = "chroma"

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""


def main():
    # Create CLI.
    parser = argparse.ArgumentParser()
    parser.add_argument("query_text", type=str, help="The query text.")
    args = parser.parse_args()
    query_text = args.query_text


    embedding_function = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

    results = db.similarity_search_with_relevance_scores(query_text, k=3)
    
    if len(results) > 0:
        print(f"Found {len(results)} results with scores:")
        for i, (doc, score) in enumerate(results):
            print(f"  Result {i+1}: Score = {score:.4f}")
            print(f"    Preview: {doc.page_content[:100]}...")
    if len(results) == 0:
        print("❌ No results found. Make sure you've run 'python create_database.py' first.")
        return
    
    if results[0][1] < 0.3:
        print(f"\n⚠️  Warning: Low relevance scores (best: {results[0][1]:.4f}). Results may not be highly relevant.")
        print("Proceeding anyway...\n")

    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    messages = prompt_template.format_messages(context=context_text, question=query_text)
    print(f"Prompt: {messages[0].content}")

    model = ChatGoogleGenerativeAI(
    model="gemini-3-flash-preview",
    google_api_key=os.environ["GEMINI_API_KEY"]
)

    response = model.invoke(messages)
    response_text = response.content

    sources = [doc.metadata.get("source", None) for doc, _score in results]
    formatted_response = f"Response: {response_text}\nSources: {sources}"
    print(formatted_response)


if __name__ == "__main__":
    main()