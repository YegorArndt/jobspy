from __future__ import annotations

import logging
import os
import secrets
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Literal

import numpy as np
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel
from jobspy import scrape_jobs
from jobspy.exception import RateLimitedException
from jobspy.model import Country

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
# Not `JobSpy:…`: scrape_jobs silences every logger with that name.
log = logging.getLogger("jobspy_service")

load_dotenv()

# Every search costs proxy traffic, so without a key the service doesn't start.
API_KEY = os.environ["JOBSPY_API_KEY"]
if not API_KEY:
    raise RuntimeError("JOBSPY_API_KEY is empty")

DECODO_USER = os.getenv("DECODO_USER")
DECODO_PASS = os.getenv("DECODO_PASS")
DECODO_HOST = os.getenv("DECODO_HOST", "gate.decodo.com")
DECODO_STICKY_PORT_START = int(os.getenv("DECODO_STICKY_PORT_START", "10001"))
DECODO_STICKY_PORT_COUNT = int(os.getenv("DECODO_STICKY_PORT_COUNT", "10"))


HAS_PROXIES = bool(DECODO_USER and DECODO_PASS)

# Only boards whose scraper raises when it gets no answer: the others return no jobs.
Board = Literal["indeed", "linkedin"]

BoardStatus = Literal["answered", "limited", "failed"]


def _build_proxies(country: Country) -> list[str] | None:
    """Exits in the country searched: a board answers a visitor from elsewhere differently."""
    if not HAS_PROXIES:
        return None
    _, country_code = country.indeed_domain_value
    user = f"user-{DECODO_USER}-country-{country_code.lower()}"
    return [
        f"http://{user}:{DECODO_PASS}@{DECODO_HOST}:{port}"
        for port in range(
            DECODO_STICKY_PORT_START,
            DECODO_STICKY_PORT_START + DECODO_STICKY_PORT_COUNT,
        )
    ]


def _require_key(
    credentials: Annotated[HTTPAuthorizationCredentials, Depends(HTTPBearer())],
) -> None:
    if not secrets.compare_digest(
        credentials.credentials.encode(), API_KEY.encode()
    ):
        raise HTTPException(status_code=401, detail="Wrong key")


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
    site_name: set[Board] = {"indeed", "linkedin"}
    proxies: list[str] | str | None = None


@app.get("/health")
def health():
    return {"status": "ok", "proxy_pool": DECODO_STICKY_PORT_COUNT if HAS_PROXIES else 0}


def _search_board(
    board: Board, req: SearchRequest, proxies: list[str] | str | None
) -> tuple[BoardStatus, list[dict]]:
    try:
        df = scrape_jobs(
            site_name=[board],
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
            proxies=proxies,
        )
    except RateLimitedException:
        log.warning("%s asks for a pause", board)
        return "limited", []
    except Exception:
        log.exception("%s failed", board)
        return "failed", []

    log.info("%s: %d jobs", board, len(df))
    return "answered", df.replace({np.nan: None}).to_dict(orient="records")


@app.post("/search", dependencies=[Depends(_require_key)])
def search(req: SearchRequest):
    log.info("/search input: %s", req.model_dump(mode="json", exclude_none=True, exclude={"proxies"}))
    try:
        country = Country.from_string(req.country_indeed)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    if country in (Country.US_CANADA, Country.WORLDWIDE):
        raise HTTPException(status_code=422, detail="Not a single country")

    proxies = req.proxies or _build_proxies(country)
    boards = sorted(req.site_name)

    # Each board on its own, so one that fails doesn't take the others' jobs with it.
    with ThreadPoolExecutor() as executor:
        results = list(
            executor.map(lambda board: _search_board(board, req, proxies), boards)
        )

    return {
        "jobs": [job for _, jobs in results for job in jobs],
        "boards": {board: status for board, (status, _) in zip(boards, results)},
    }
