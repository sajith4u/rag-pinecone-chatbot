# chat.py
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import PromptTemplate

load_dotenv()

# LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)  # or gpt-4o for better quality

# Embeddings & Vector Store
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
vectorstore = PineconeVectorStore.from_existing_index(
    index_name=os.getenv("PINECONE_INDEX_NAME"),
    embedding=embeddings
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 6})

# Memory
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

# Optional: nicer prompt
prompt_template = """You are a helpful assistant. Use the following context to answer the question.
If you don't know the answer, just say you don't know.

Context:
{context}

Question: {question}
Chat History: {chat_history}

Answer in a clear and friendly way:"""

PROMPT = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question", "chat_history"]
)

# RAG Chain
qa_chain = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=retriever,
    memory=memory,
    combine_documents_chain_kwargs={"prompt": PROMPT},
    verbose=False
)

# ==========================
# Simple chat loop
# ==========================
print("\nRAG Chatbot is ready! (type 'exit' or 'quit' to stop)\n")
while True:
    question = input("You: ").strip()
    if question.lower() in ["exit", "quit", "bye"]:
        print("Goodbye!")
        break
    if not question:
        continue

    result = qa_chain.invoke({"question": question})
    print(f"Bot: {result['answer']}\n")