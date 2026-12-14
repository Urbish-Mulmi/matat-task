
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from generation import ask as ask_question

app = FastAPI(title="Tavor Trail Gear - RAG API")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class Source(BaseModel):
    document: str
    passage: str


class AskResponse(BaseModel):
    answer: str
    answerable: bool
    sources: list[Source]



from time import perf_counter

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    question = req.question.strip()

    if not question:
        raise HTTPException(status_code=422, detail="Question is empty")

    start = perf_counter()
    print(f"\n[API] Question received: {question}", flush=True)

    try:
        print("[API] Starting RAG pipeline...", flush=True)

        result = ask_question(question)

        print(
            f"[API] RAG pipeline completed in {perf_counter() - start:.2f}s",
            flush=True
        )
        print("[API] Sending response to client\n", flush=True)

        return AskResponse(
            answer=result["answer"],
            answerable=result["answerable"],
            sources=result["sources"],
        )

    except Exception as e:
        print(f"[API] Error processing question: {e}", flush=True)
        raise HTTPException(
            status_code=503,
            detail="Unable to process question. Try again."
        )
