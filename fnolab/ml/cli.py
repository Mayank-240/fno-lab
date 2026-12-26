"""`fnolab ml build | train | suggest | status`."""
from __future__ import annotations


def refresh_inputs(log=print) -> None:
    """The cheap daily part: the day-quality mask and the feature table (no backtests, no model fits, no trials)."""
    from fnolab.ml import features, quality

    quality.build(log=log)
    f = features.build(log=log)
    log(f"features: {len(f)} sessions through {f['d'].iloc[-1].date()}")


def main(action: str) -> None:
    from fnolab.ml import labels, pipeline, registry, suggest

    if action == "build":
        refresh_inputs()
        labels.build()
        print(labels.summary().T.to_string())
    elif action == "train":
        pipeline.train()
        action = "suggest"
    if action == "suggest":
        s = suggest.suggestions()
        if not s["ready"]:
            print(s["why"])
            return
        print(f"\nReading for {s['for_session']} (data through {s['data_through']}). {s['headline']}")
        if not s["readable"]:
            print("No reading: too many inputs are missing: " + ", ".join(s["missing_inputs"]))
        for i in s["items"]:
            o = i["oos"]
            print(f"  {i['label']:<34} {i['status']:<12} filter says {i['reading']:<5} | out of sample: take-all "
                  f"{o['take_all_total']:>10,.0f}, filtered {o['filtered_total']:>10,.0f}, p {o['permutation_p']:.3f}")
        v = s["volatility"]["next"]
        print(f"  Realised volatility forecast after {v['after_session']}: {v['forecast']:.1f}% (last session {v['last_realised']:.1f}%)")
        print(f"  Trials logged so far: {s['trials']['total']}. These are backtest results, not advice.")
    elif action == "status":
        print(f"trials: {registry.count()} {registry.families()}")
        t = registry.trials()
        if len(t):
            print(t[["id", "logged_at", "kind", "family", "name", "start", "end"]].to_string(index=False))
