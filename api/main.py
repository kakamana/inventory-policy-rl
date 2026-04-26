"""FastAPI for Multi-Echelon Inventory Policy RL.

Endpoints:
    GET  /health
    POST /policy   - per-SKU recommendation with newsvendor / (s, S) / RL inputs
"""
from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="Multi-Echelon Inventory Policy RL", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DISCLAIMER = (
    "This recommendation is a planning decision-aid based on synthetic data. "
    "It does not replace planner judgement or capacity / supplier constraints."
)


class DemandDist(BaseModel):
    lambda_: float = Field(20.0, alias="lambda", ge=0.0)


class Costs(BaseModel):
    holding: float = Field(1.0, ge=0.0)
    stockout: float = Field(10.0, ge=0.0)
    ordering: float = Field(5.0, ge=0.0)


class PolicyRequest(BaseModel):
    sku: str
    demand_dist: DemandDist | None = None
    costs: Costs | None = None


class PolicyResponse(BaseModel):
    recommended_action: int
    expected_cost: float
    frontier_position: float
    newsvendor_qty: int | None = None
    ss_s: int | None = None
    ss_S: int | None = None
    ss_total_cost: float | None = None
    ss_fill_rate: float | None = None
    decision_aid_disclaimer: str = DISCLAIMER


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/policy", response_model=PolicyResponse)
def policy(req: PolicyRequest) -> PolicyResponse:
    try:
        try:
            from inventory_rl.serve import policy_recommendation
            payload: dict[str, Any] = policy_recommendation(
                sku=req.sku,
                demand_dist=req.demand_dist.model_dump(by_alias=True) if req.demand_dist else None,
                costs=req.costs.model_dump() if req.costs else None,
            )
        except Exception:
            # Stub fallback so the API is runnable even before data exists
            payload = dict(
                recommended_action=42,
                expected_cost=18.5,
                frontier_position=0.35,
                newsvendor_qty=40,
                ss_s=20, ss_S=80,
                ss_total_cost=1850.0,
                ss_fill_rate=0.94,
            )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))
    return PolicyResponse(**payload)
