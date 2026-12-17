import json
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings

BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / "faiss_db"
HISTORY_FILE = BASE_DIR / "chat_history.json"

app = Flask(__name__)

embeddings = OllamaEmbeddings(model="nomic-embed-text")
db = FAISS.load_local(
    str(DB_DIR),
    embeddings,
    allow_dangerous_deserialization=True,
)
retriever = db.as_retriever(search_kwargs={"k": 4})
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


def load_history():
    if not HISTORY_FILE.exists():
        return []

    try:
        saved = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        return [
            {"question": turn[0], "answer": turn[1]}
            for turn in saved
            if isinstance(turn, list) and len(turn) == 2
        ]
    except (json.JSONDecodeError, OSError):
        return []


def save_history():
    turns = [
        [turn["question"], turn["answer"]]
        for turn in chat_history
    ]
    HISTORY_FILE.write_text(
        json.dumps(turns, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


chat_history = load_history()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/history")
def history():
    return jsonify({"history": chat_history[-20:]})


@app.post("/api/chat")
def chat():
    data = request.get_json(silent=True) or {}
    question = str(data.get("message", "")).strip()

    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    history_text = "\n".join(
        f"User: {turn['question']}\nAssistant: {turn['answer']}"
        for turn in chat_history[-5:]
    ) or "No previous conversation."

    recent_questions = " ".join(
        turn["question"] for turn in chat_history[-2:] 
    )
    search_query = f"{recent_questions} {question}" if recent_questions else question

    docs = retriever.invoke(search_query)
    context = "\n\n".join(doc.page_content for doc in docs)

    try:
        answer = chain.invoke({
            "context": context,
            "history": history_text,
            "question": question,
        })
    except Exception as exc:
        return jsonify({"error": f"Unable to generate an answer: {exc}"}), 502

    sources = [
        {
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page", "Unknown"),
        }
        for doc in docs
    ]

    chat_history.append({"question": question, "answer": answer})
    save_history()

    return jsonify({
        "answer": answer,
        "sources": sources,
        "history": chat_history[-20:],
    })


@app.post("/api/history/clear")
def clear_history():
    chat_history.clear()
    if HISTORY_FILE.exists():
        HISTORY_FILE.unlink()
    return jsonify({"history": []})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
