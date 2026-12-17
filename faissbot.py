import json
from pathlib import Path

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / "faiss_db"
HISTORY_FILE = BASE_DIR / "chat_history.json"

# Load the saved FAISS index using the same embedding model as faissdb.py.
embeddings = OllamaEmbeddings(model="nomic-embed-text")
db = FAISS.load_local(
    str(DB_DIR),
    embeddings,
    allow_dangerous_deserialization=True,
)
retriever = db.as_retriever(search_kwargs={"k": 4})
print("Chunks in database:", db.index.ntotal)

# Configure the assistant for the Blue Star AC brochure.
llm = ChatOllama(model="llama3.2", temperature=0)

prompt = ChatPromptTemplate.from_template("""
You are a helpful Blue Star 2-ton D-Series split AC assistant.
Answer only using the supplied brochure context. Use the conversation history
only to understand the user's current question and remember earlier answers.
Use accurate model information. The model numbers in this brochure are IA324VNU and IB324VNU.
If the answer is not in the brochure or conversation history, say "I don't know".

Conversation history:
{history}

Manual context:
{context}

Question: {question}
""")

chain = prompt | llm | StrOutputParser()

chat_history = []
if HISTORY_FILE.exists():
    try:
        saved_history = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        chat_history = [
            (turn[0], turn[1])
            for turn in saved_history
            if isinstance(turn, list) and len(turn) == 2
        ]
    except (json.JSONDecodeError, OSError):
        chat_history = []

print("\nBlue Star AC assistant ready! Type 'exit' to stop.\n")
if chat_history:
    print(f"Restored {len(chat_history)} previous conversation turns.")

while True:
    question = input("You: ").strip()
    if not question:
        continue

    if question.lower() in ["exit", "quit", "bye"]:
        print("Bot: Goodbye!")
        break

    # Previous questions provide context for follow-up searches.
    history_text = "\n".join(
        f"User: {old_question}\nAssistant: {old_answer}"
        for old_question, old_answer in chat_history[-5:] 
    ) or "No previous conversation."

    search_query = question
    if chat_history:
        recent_questions = " ".join(
            old_question for old_question, _ in chat_history[-2:] 
        )
        search_query = f"{recent_questions} {question}"

    docs = retriever.invoke(search_query)
    context = "\n\n".join(d.page_content for d in docs)

    answer = chain.invoke({
        "context": context,
        "history": history_text,
        "question": question,
    })
    print("Bot:", answer)

    chat_history.append((question, answer))
    HISTORY_FILE.write_text(
        json.dumps(chat_history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("Sources:", ", ".join(
        f"{d.metadata['source']} (page {d.metadata['page']})" for d in docs
    ))
    print()
    