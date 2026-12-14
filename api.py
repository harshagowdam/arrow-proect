import sqlite3

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ValidationError

from agents import PlannerServiceError, run_plan
from assistant import EXAMPLES, RetailQuery, ask, catalog, execute
from planning_tools import PlanRequest

app = FastAPI(title="Favorita retail forecasts")


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    use_llm: bool = False


@app.get("/catalog")
def get_catalog():
    return {**catalog(), "examples": EXAMPLES}


@app.post("/query")
def query(body: RetailQuery):
    try:
        return execute(body)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/ask")
def chat(body: Question):
    try:
        return ask(body.question, use_llm=body.use_llm)
    except (ValueError, ValidationError) as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            503,
            "The language-model service could not complete the request. Offline example queries remain available.",
        ) from exc


@app.post("/plan")
def plan(body: PlanRequest):
    """Run one isolated demand review or replenishment simulation."""
    try:
        return run_plan(body)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except PlannerServiceError as exc:
        raise HTTPException(503, str(exc)) from exc
    except (FileNotFoundError, sqlite3.OperationalError) as exc:
        raise HTTPException(
            503, "Use the upgraded results folder or regenerate it with train.py."
        ) from exc
