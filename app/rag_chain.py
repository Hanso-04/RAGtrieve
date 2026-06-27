"""
RAG chain service: wires retrieval + prompt engineering + LLM generation
together to answer questions grounded in retrieved document context.

This is the 'Generative AI + prompt engineering' core of the system.
"""
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from app.config import settings
from app.vectorstore import get_retriever

# Prompt engineering: explicitly instructs the model to answer ONLY from
# context and admit uncertainty rather than hallucinate - this is the
# single most important guardrail in a RAG system.
PROMPT_TEMPLATE = """You are a helpful assistant answering questions based ONLY on the provided context.

Rules:
- Answer using only the information in the context below.
- If the answer isn't in the context, say "I don't have enough information in the document to answer that."
- Be concise and direct. Do not make up information.
- If relevant, mention which part of the document the answer came from.

Context:
{context}

Question: {question}

Answer:"""

qa_prompt = PromptTemplate(
    template=PROMPT_TEMPLATE,
    input_variables=["context", "question"],
)

llm = ChatGoogleGenerativeAI(
    model=settings.LLM_MODEL,
    temperature=settings.LLM_TEMPERATURE,
    google_api_key=settings.GOOGLE_API_KEY,
)


def _format_docs(docs):
    """Concatenates retrieved chunks into a single context string for the prompt."""
    return "\n\n".join(doc.page_content for doc in docs)


def get_qa_chain(collection_name: str):
    """
    Builds a RAG chain for a given document collection using LCEL
    (LangChain Expression Language) - the current idiomatic way to
    compose chains, replacing the older RetrievalQA abstraction.

    Flow: question -> retriever fetches top-k relevant chunks ->
    chunks formatted + injected into prompt -> LLM generates grounded answer.
    """
    retriever = get_retriever(collection_name)

    chain = (
        {"context": retriever | _format_docs, "question": RunnablePassthrough()}
        | qa_prompt
        | llm
        | StrOutputParser()
    )
    return chain, retriever


def answer_question(collection_name: str, question: str):
    """Runs the full RAG pipeline and returns answer + source chunks used."""
    chain, retriever = get_qa_chain(collection_name)

    answer = chain.invoke(question)
    retrieved_docs = retriever.invoke(question)

    sources = [
        {
            "content": doc.page_content[:200] + "...",
            "page": str(doc.metadata.get("page", "N/A")),
        }
        for doc in retrieved_docs
    ]

    return {
        "answer": answer,
        "sources": sources,
    }
