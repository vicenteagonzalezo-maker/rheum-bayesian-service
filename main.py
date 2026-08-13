from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional, List
import numpy as np
import math

app = FastAPI()

class BinaryData(BaseModel):
    n_events_treatment: Optional[int] = None
    n_total_treatment: Optional[int] = None
    n_events_control: Optional[int] = None
    n_total_control: Optional[int] = None

class ContinuousData(BaseModel):
    mean_diff: Optional[float] = None
    se_or_ci_lower: Optional[float] = None
    ci_upper: Optional[float] = None
    n_treatment: Optional[int] = None
    n_control: Optional[int] = None

class Study(BaseModel):
    pmid: str
    outcome_type: str
    comparative_design: bool
    binary_data: Optional[BinaryData] = None
    continuous_data: Optional[ContinuousData] = None

class MetaAnalysisRequest(BaseModel):
    studies: List[Study]

def log_or_from_binary(events_t, n_t, events_c, n_c):
    a, b, c, d = events_t, n_t - events_t, events_c, n_c - events_c
    if 0 in (a, b, c, d):
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    log_or = math.log((a * d) / (b * c))
    se = math.sqrt(1/a + 1/b + 1/c + 1/d)
    return log_or, se

def normal_cdf(x, mean, sd):
    return 0.5 * (1 + math.erf((x - mean) / (sd * math.sqrt(2))))

@app.post("/meta-analysis")
def run_meta_analysis(request: MetaAnalysisRequest):
    usable, excluded = [], []

    for s in request.studies:
        if not s.comparative_design:
            excluded.append({"pmid": s.pmid, "reason": "sin diseño comparativo"})
            continue
        if s.outcome_type == "binary":
            bd = s.binary_data
            if not bd or None in (bd.n_events_treatment, bd.n_total_treatment,
                                    bd.n_events_control, bd.n_total_control):
                excluded.append({"pmid": s.pmid, "reason": "datos binarios incompletos"})
                continue
        else:
            cd = s.continuous_data
            if not cd or None in (cd.mean_diff, cd.se_or_ci_lower, cd.ci_upper):
                excluded.append({"pmid": s.pmid, "reason": "datos continuos incompletos"})
                continue
        usable.append(s)

    if len(usable) < 2:
        return {
            "status": "insufficient_data",
            "n_usable": len(usable),
            "excluded": excluded,
            "message": "Se requieren al menos 2 estudios comparativos con datos completos."
        }

    effects, variances = [], []
    for s in usable:
        if s.outcome_type == "binary":
            bd = s.binary_data
            effect, se = log_or_from_binary(bd.n_events_treatment, bd.n_total_treatment,
                                             bd.n_events_control, bd.n_total_control)
        else:
            cd = s.continuous_data
            effect = cd.mean_diff
            se = (cd.ci_upper - cd.se_or_ci_lower) / (2 * 1.96)
        effects.append(effect)
        variances.append(se ** 2)

    effects, variances = np.array(effects), np.array(variances)
    weights = 1 / variances
    posterior_mean = float(np.sum(weights * effects) / np.sum(weights))
    posterior_sd = math.sqrt(1 / np.sum(weights))
    ci_lower = posterior_mean - 1.96 * posterior_sd
    ci_upper = posterior_mean + 1.96 * posterior_sd
    prob_benefit = 1 - normal_cdf(0, posterior_mean, posterior_sd)

    return {
        "status": "ok",
        "n_usable": len(usable),
        "n_excluded": len(excluded),
        "excluded": excluded,
        "posterior_mean": round(posterior_mean, 4),
        "posterior_sd": round(posterior_sd, 4),
        "ci_95_lower": round(ci_lower, 4),
        "ci_95_upper": round(ci_upper, 4),
        "probability_of_benefit": round(prob_benefit, 4)
    }

@app.get("/")
def health_check():
    return {"status": "ok"}
