from __future__ import annotations

import logging
import os

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from jobspy import scrape_jobs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
log = logging.getLogger("JobSpy:api")

load_dotenv()

DECODO_USER = os.getenv("DECODO_USER")
DECODO_PASS = os.getenv("DECODO_PASS")
DECODO_HOST = os.getenv("DECODO_HOST", "gate.decodo.com")
DECODO_COUNTRY = os.getenv("DECODO_COUNTRY", "us").strip().lower()
DECODO_STICKY_PORT_START = int(os.getenv("DECODO_STICKY_PORT_START", "10001"))
DECODO_STICKY_PORT_COUNT = int(os.getenv("DECODO_STICKY_PORT_COUNT", "10"))


def _build_default_proxies() -> list[str] | None:
    if not (DECODO_USER and DECODO_PASS):
        return None
    user = (
        f"user-{DECODO_USER}-country-{DECODO_COUNTRY}"
        if DECODO_COUNTRY
        else DECODO_USER
    )
    return [
        f"http://{user}:{DECODO_PASS}@{DECODO_HOST}:{port}"
        for port in range(
            DECODO_STICKY_PORT_START,
            DECODO_STICKY_PORT_START + DECODO_STICKY_PORT_COUNT,
        )
    ]


DEFAULT_PROXIES = _build_default_proxies()

app = FastAPI(title="JobSpy API", version="1.0.0")


class SearchRequest(BaseModel):
    search_term: str
    location: str | None = None
    distance: int | None = 50
    is_remote: bool = False
    easy_apply: bool | None = None
    job_type: str | None = None
    results_wanted: int = 15
    country_indeed: str = "usa"
    hours_old: int | None = None
    description_format: str = "markdown"
    site_name: list[str] | None = None
    proxies: list[str] | str | None = None


@app.get("/health")
def health():
    return {"status": "ok", "proxy_pool": len(DEFAULT_PROXIES) if DEFAULT_PROXIES else 0}


@app.post("/search")
def search(req: SearchRequest):
    log.info("/search input: %s", req.model_dump(exclude_none=True))
    log.info(
        "/search using proxies: %s",
        "caller-supplied"
        if req.proxies
        else f"default pool ({len(DEFAULT_PROXIES) if DEFAULT_PROXIES else 0} endpoints)",
    )
    try:
        df = scrape_jobs(
            site_name=req.site_name or ["indeed", "linkedin", "glassdoor", "google", "zip_recruiter"],
            search_term=req.search_term,
            location=req.location,
            distance=req.distance,
            is_remote=req.is_remote,
            easy_apply=req.easy_apply,
            job_type=req.job_type,
            results_wanted=req.results_wanted,
            country_indeed=req.country_indeed,
            hours_old=req.hours_old,
            description_format=req.description_format,
            proxies=req.proxies or DEFAULT_PROXIES,
        )

        if df.empty:
            log.info("/search result: 0 jobs")
            return {"jobs": []}

        import numpy as np
        df = df.replace({np.nan: None})
        log.info("/search result: %d jobs", len(df))
        return {"jobs": df.to_dict(orient="records")}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
