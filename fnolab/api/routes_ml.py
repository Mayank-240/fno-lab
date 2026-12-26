"""Strategy model: read-only views of what fnolab/ml has built. Training runs from the command line
(`fnolab ml build`, `fnolab ml train`); nothing here writes a trial or touches the locked dates. The
suggestion list refits the six small take/skip models on the development slice to read the next session; the result
is cached until the data changes."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from fnolab import ml
from fnolab.api.serial import clean

router = APIRouter()


def _results() -> dict:
    from fnolab.ml import pipeline

    res = pipeline.results()
    if res is None:
        raise HTTPException(409, "The models have not been trained yet. Run: uv run fnolab ml train")
    return res


@router.get("/api/ml/suggestions")
def ml_suggestions():
    from fnolab.ml import suggest

    try:
        return clean(suggest.suggestions())
    except FileNotFoundError:
        raise HTTPException(409, "The model's data has not been built yet. Run: uv run fnolab ml build")


@router.get("/api/ml/template/{key}")
def ml_template(key: str):
    """One template's full evidence: fold-by-fold results, the out-of-sample day list, calibration and coefficients."""
    res = _results()
    if key not in res["templates"]:
        raise HTTPException(404, "No such template.")
    from fnolab.ml import features, labels, suggest

    t = res["templates"][key]
    return clean({"key": key, **t, "status": suggest.status_of(t), "spec": labels.TEMPLATES[t.get("base", key)]["spec"],
                  "feature_labels": {f["key"]: f["label"] for f in features.FEATURES}, "slice": res["slice"]})


@router.get("/api/ml/overview")
def ml_overview():
    """The scaffolding's own state: trials logged, the holdout lock, usable sessions, the inputs and the templates."""
    from fnolab.ml import features, labels, pipeline, quality, registry

    q = quality.table()
    dev = q[(q["d"] >= str(ml.DEV_START)) & (q["d"] <= str(ml.DEV_END))]
    t = registry.trials()
    trials = [{"id": int(r.id), "logged_at": r.logged_at, "kind": r.kind, "family": r.family, "name": r.name, "start": r.start,
               "end": r.end, "sharpe_daily": r.metrics.get("sharpe_daily"), "verdict": r.metrics.get("verdict")}
              for r in t.itertuples()]
    return clean({
        "underlying": ml.UNDERLYING, "entry_time": ml.ENTRY_TIME,
        "slices": {"development": [str(ml.DEV_START), str(ml.DEV_END)], "model": [str(pipeline.MODEL_START), str(ml.DEV_END)],
                   "holdout_from": str(ml.HOLDOUT_START)},
        "quality": {"sessions": int(len(dev)), "usable": int(dev["ok"].sum()),
                    "excluded": [{"date": str(r.d.date()), "reason": r.reason} for r in dev[~dev["ok"]].itertuples()],
                    "since_holdout": {"sessions": int((q["d"] >= str(ml.HOLDOUT_START)).sum()),
                                      "usable": int(q[q["d"] >= str(ml.HOLDOUT_START)]["ok"].sum())}},
        "trials": {"total": registry.count(), "by_family": registry.families(), "rows": trials},
        "features": [{**f, "used": f["key"] in pipeline.INPUTS} for f in features.FEATURES],
        "templates": [{"key": k, "label": v["label"], "family": v["family"], "describe": v["describe"],
                       "defined_risk": v["defined_risk"]} for k, v in labels.TEMPLATES.items()],
        "trained": pipeline.results() is not None,
    })


@router.get("/api/ml/research")
def ml_research():
    """Second-round work, each part present only once it has been built: multi-day trades, the replication on another
    index, the paper forward test, the re-scoring of earlier results and the volatility-forecast comparison."""
    import json

    def read(name: str):
        p = ml.ML_DIR / name
        return json.loads(p.read_text()) if p.exists() else None

    from fnolab.ml import holds, paper, replicate

    return clean({"holds": holds.results(), "replication": replicate.results(), "paper": paper.results(),
                  "rescore": read("rescore.json"), "volatility_models": read("volfc_scores.json"),
                  "calibration": read("calibration.json")})
