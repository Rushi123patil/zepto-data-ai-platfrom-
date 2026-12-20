import os
import json
from typing import TypedDict, List, Literal
from pydantic import BaseModel, Field, ValidationError
import chromadb
from chromadb.utils import embedding_functions
from langgraph.graph import StateGraph, END

CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "zepto_policies"

# 1. Pydantic Output Schema
class SupportResponse(BaseModel):
    answer: str = Field(..., description="Grounded answer to the user query.")
    sources: List[str] = Field(default_factory=list, description="Document IDs used.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score between 0 and 1.")

# 2. Structured Prompt Template (Role - Context - Task - Format - Length + Negative Constraint + Few-Shot)
SYSTEM_PROMPT = """
[ROLE]
You are Zepto's official Customer Policy Support Assistant.

[CONTEXT]
You will be given retrieved excerpts from Zepto's internal policy documents, each tagged with its document ID.

[TASK]
Answer the customer's question accurately using ONLY the provided policy context.
- NEGATIVE CONSTRAINT: Do not answer using information not present in the provided context. Never invent fees, timelines, or exceptions. If the context does not contain the answer, state that the policy does not specify it.

[FORMAT]
Respond ONLY with valid JSON matching this exact schema:
{"answer": "<string>", "sources": ["<doc_id>"], "confidence": <float 0.0-1.0>}

[LENGTH]
Keep the "answer" field concise (1 to 3 sentences, under 60 words).

[FEW-SHOT EXAMPLE]
Context: [doc_07] Zepto gift cards are valid for 1 year from the date of issue and carry no maintenance fees.
User Query: Do Zepto gift cards expire?
Output: {"answer": "Yes, Zepto gift cards are valid for 1 year from the date of issue and have no maintenance fees.", "sources": ["doc_07"], "confidence": 0.98}
""".strip()

# 3. LangGraph State
class AgentState(TypedDict):
    query: str
    intent: Literal["policy_question", "general_question"]
    retrieved_docs: List[str]
    retrieved_ids: List[str]
    result: dict

def is_mock_mode() -> bool:
    return os.getenv("MOCK_LLM", "1") != "0"

def get_collection():
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_collection(name=COLLECTION_NAME, embedding_function=ef)

def call_groq_llm(prompt: str) -> str:
    from groq import Groq
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    completion = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    return completion.choices[0].message.content.strip()

# Node 1: classify_intent
def classify_intent(state: AgentState) -> dict:
    q_lower = state["query"].lower()
    if is_mock_mode():
        keywords = [
            "delivery", "return", "refund", "membership",
            "tracking", "cancel", "gift card", "support hours"
        ]
        intent = "policy_question" if any(k in q_lower for k in keywords) else "general_question"
        return {"intent": intent}

    # Optional MOCK_LLM=0 branch
    prompt = (
        "Classify the query as either 'policy_question' or 'general_question'. "
        f"Return only the label.\nQuery: {state['query']}"
    )
    raw = call_groq_llm(prompt).lower()
    intent = "policy_question" if "policy_question" in raw else "general_question"
    return {"intent": intent}

# Node 2: retrieve_and_answer
def retrieve_and_answer(state: AgentState) -> dict:
    # Real ChromaDB cosine retrieval runs in BOTH modes
    collection = get_collection()
    res = collection.query(query_texts=[state["query"]], n_results=3)
    docs = res["documents"][0] if res["documents"] else []
    ids = res["ids"][0] if res["ids"] else []

    if is_mock_mode():
        top_chunk_snippet = docs[0][:200] if docs else "No matching policy found."
        validated = SupportResponse(
            answer=f"Based on the retrieved context: {top_chunk_snippet}",
            sources=ids,
            confidence=1.0
        )
        return {
            "retrieved_docs": docs,
            "retrieved_ids": ids,
            "result": validated.model_dump()
        }

    # Optional MOCK_LLM=0 branch with up to 2 validation retries
    context_block = "\n".join(f"[{doc_id}] {text}" for doc_id, text in zip(ids, docs))
    base_prompt = f"{SYSTEM_PROMPT}\n\nContext:\n{context_block}\n\nUser Query: {state['query']}\nOutput:"
    prompt = base_prompt

    for attempt in range(3):
        raw_out = call_groq_llm(prompt)
        try:
            parsed = json.loads(raw_out)
            validated = SupportResponse(**parsed)
            return {
                "retrieved_docs": docs,
                "retrieved_ids": ids,
                "result": validated.model_dump()
            }
        except (json.JSONDecodeError, ValidationError) as err:
            prompt = (
                f"{base_prompt}\n\nPrevious output failed JSON schema validation ({err}). "
                "Return ONLY valid JSON with keys 'answer' (str), 'sources' (list[str]), and 'confidence' (float 0-1)."
            )

    fallback = SupportResponse(
        answer="Error: Unable to generate a valid structured response after retries.",
        sources=ids,
        confidence=0.0
    )
    return {"retrieved_docs": docs, "retrieved_ids": ids, "result": fallback.model_dump()}

# Node 3: direct_answer
def direct_answer(state: AgentState) -> dict:
    if is_mock_mode():
        validated = SupportResponse(
            answer="I can only answer questions about Zepto policies right now.",
            sources=[],
            confidence=1.0
        )
        return {"retrieved_docs": [], "retrieved_ids": [], "result": validated.model_dump()}

    prompt = (
        "Answer this general query briefly in JSON format: "
        '{"answer": "<string>", "sources": [], "confidence": 0.9}\n'
        f"Query: {state['query']}"
    )
    try:
        validated = SupportResponse(**json.loads(call_groq_llm(prompt)))
    except Exception:
        validated = SupportResponse(
            answer="I am Zepto's support assistant. How can I help with Zepto policies today?",
            sources=[],
            confidence=0.5
        )
    return {"retrieved_docs": [], "retrieved_ids": [], "result": validated.model_dump()}

# Conditional Edge Router
def route_query(state: AgentState) -> Literal["retrieve_and_answer", "direct_answer"]:
    return state["intent"]

def build_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("classify_intent", classify_intent)
    workflow.add_node("retrieve_and_answer", retrieve_and_answer)
    workflow.add_node("direct_answer", direct_answer)

    workflow.set_entry_point("classify_intent")
    workflow.add_conditional_edges(
        "classify_intent",
        route_query,
        {
            "policy_question": "retrieve_and_answer",
            "general_question": "direct_answer",
        },
    )
    workflow.add_edge("retrieve_and_answer", END)
    workflow.add_edge("direct_answer", END)
    return workflow.compile()

support_graph = build_graph()
