from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from jobspy import scrape_jobs

app = FastAPI(title="JobSpy API", version="1.0.0")


class SearchRequest(BaseModel):
    search_term: str
    location: str | None = None
    distance: int | None = 50
    is_remote: bool = False
    job_type: str | None = None
    results_wanted: int = 15
    country: str = "usa"
    hours_old: int | None = None
    description_format: str = "markdown"
    site_name: list[str] | None = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/search")
def search(req: SearchRequest):
    try:
        df = scrape_jobs(
            site_name=req.site_name or ["indeed", "linkedin", "glassdoor", "google", "zip_recruiter"],
            search_term=req.search_term,
            location=req.location,
            distance=req.distance,
            is_remote=req.is_remote,
            job_type=req.job_type,
            results_wanted=req.results_wanted,
            country_indeed=req.country,
            hours_old=req.hours_old,
            description_format=req.description_format,
        )

        if df.empty:
            return {"jobs": []}

        df = df.where(df.notnull(), None)
        return {"jobs": df.to_dict(orient="records")}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
