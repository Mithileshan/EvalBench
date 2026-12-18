from fastapi import APIRouter, HTTPException, Response
from app.database.store import fetch, history
from app.evaluation.runner import export_csv, run
from app.schemas import Comparison

router = APIRouter()


@router.post("/runs")
def evaluate(request: Comparison):
    try:
        return run(request)
    except ValueError as exc:
        raise HTTPException(422, "Invalid evaluation configuration") from exc


@router.get("/runs")
def index():
    return history()


@router.get("/runs/{key}")
def detail(key: str, csv: bool = False):
    report = fetch(key)
    if not report:
        raise HTTPException(404, "Unknown run")
    return Response(export_csv(report), media_type="text/csv") if csv else report
