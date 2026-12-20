from fastapi import FastAPI
from pydantic import BaseModel
from graph import support_graph, SupportResponse

app = FastAPI(title="Zepto Support Assistant", version="1.0.0")

class QueryRequest(BaseModel):
    query: str

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/ask", response_model=SupportResponse)
def ask_assistant(payload: QueryRequest):
    final_state = support_graph.invoke({"query": payload.query})
    return final_state["result"]
