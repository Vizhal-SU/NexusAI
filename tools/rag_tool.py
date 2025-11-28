import requests
import time
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from app import mcp

load_dotenv()

rag_llm = GoogleGenerativeAI(model="gemini-2.5-pro")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)

class RagUrlInput(BaseModel):
    url: str = Field(description="The URL of the webpage to analyze.")
    query: str = Field(description="The specific question to answer based on the webpage content.")

def fetch_and_clean_content(url: str) -> str:
    """Fetches a URL and converts HTML to clean, readable text."""
    headers = {
        "User-Agent": "NexusAI_Research/1.0 (bot@nexusai.com)", # User-Agent for SEC.gov
        "Accept-Encoding": "gzip, deflate",
        "Host": "www.sec.gov" if "sec.gov" in url else None
    }
    # Remove Host header if not SEC (requests handles it automatically otherwise)
    if headers["Host"] is None:
        del headers["Host"]

    try:
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Remove massive tables/scripts that burn tokens but add little semantic value
        for element in soup(["script", "style", "nav", "footer", "header", "svg", "path"]):
            element.extract()
            
        text = soup.get_text()
        
        # Clean up whitespace
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        clean_text = '\n'.join(chunk for chunk in chunks if chunk)
        
        return clean_text
        
    except Exception as e:
        raise ValueError(f"Failed to fetch URL: {str(e)}")

def create_vectorstore_in_batches(docs, embedding_model, batch_size=15, delay=1.5):
    """
    Embeds documents in small batches with a delay to respect API rate limits.
    """
    total_docs = len(docs)
    print(f"--- Embedding {total_docs} chunks in batches of {batch_size} ---")
    
    vectorstore = None
    
    for i in range(0, total_docs, batch_size):
        batch = docs[i : i + batch_size]
        try:
            # Create store for the first batch, then add to it
            if vectorstore is None:
                vectorstore = FAISS.from_documents(batch, embedding_model)
            else:
                vectorstore.add_documents(batch)
            
            print(f"   Embedded batch {i//batch_size + 1}/{(total_docs + batch_size - 1)//batch_size}")
            
            # Sleep to respect rate limits (Requests Per Minute)
            time.sleep(delay)
            
        except Exception as e:
            print(f"Warning: Failed to embed batch starting at index {i}. Error: {e}")
            # Continue to try the next batch instead of crashing entirely
            continue
            
    return vectorstore

@mcp.tool()
def research_url_with_rag(request: RagUrlInput) -> dict:
    """
    Fetches a webpage, processes it with embeddings, and answers a question. Can be used to summarize SEC filings or other web content.
    """
    try:
        print(f"--- RAG Tool: Fetching content from {request.url} ---")
        
        # 1. Fetch
        raw_text = fetch_and_clean_content(request.url)
        if len(raw_text) < 100:
            return {"error": "The page content was empty or blocked."}

        print(f"--- RAG Tool: Processing {len(raw_text)} characters ---")

        # 2. Chunk
        docs = text_splitter.create_documents([raw_text])
        
        # 3. Embed & Index
        vectorstore = create_vectorstore_in_batches(docs, embeddings)
        
        if not vectorstore:
            return {"error": "Failed to create vector store from documents."}

        retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
        
        # 4. Retrieve & Generate
        template = """
        You are an expert researcher. Use the following context (scraped from a webpage)
        to answer the user's query. 
        
        If the answer is not in the context, say "I couldn't find that information in the provided page."
        
        Context:
        {context}
        
        Query:
        {query}
        
        Answer:
        """
        prompt = PromptTemplate.from_template(template)

        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        rag_chain = (
            {"context": retriever | format_docs, "query": RunnablePassthrough()}
            | prompt
            | rag_llm
            | StrOutputParser()
        )
        
        # 5. Invoke
        summary = rag_chain.invoke(request.query)
        
        return {
            "url": request.url,
            "query": request.query,
            "summary": summary
        }
        
    except Exception as e:
        return {"error": f"RAG pipeline failed: {str(e)}"}

if __name__ == "__main__":
    test_url = "https://www.sec.gov/Archives/edgar/data/1318605/000162828025003063/tsla-20241231.htm" 
    test_query = "Summarize Tesla's financial performance."
    
    print(f"Testing RAG on: {test_url}")
    result = research_url_with_rag(RagUrlInput(url=test_url, query=test_query))
    print(result)