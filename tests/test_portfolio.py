"""Portfolio and F&O position checks."""
import pandas as pd


def test_fo_positions_payoff():
    from fnolab.analysis import stock
    from fnolab.portfolio import review

    ch, info = stock.option_chain("RELIANCE")
    k = float(ch["Strike"].iloc[len(ch) // 2])
    pos = pd.DataFrame([{"symbol": "RELIANCE", "expiry": info["expiry"], "strike": k, "type": "CE", "qty": -info["lot"], "avg_price": 20.0},
                        {"symbol": "RELIANCE", "expiry": info["expiry"], "strike": 0.0, "type": "FUT", "qty": info["lot"], "avg_price": info["spot"]},
                        {"symbol": "RELIANCE", "expiry": info["expiry"], "strike": 1.0, "type": "PE", "qty": 1, "avg_price": 1.0}])
    fo = review.fo_positions(pos, {"RELIANCE": 100})
    assert len(fo["table"]) == 2 and len(fo["missing"]) == 1
    p = fo["payoffs"]["RELIANCE"]
    # covered call: above the strike the F&O P&L is flat
    hi = p["fo"][p["x"] > k * 1.02]
    assert abs(hi.max() - hi.min()) < 1e-6
    assert p["shares"] == 100


def test_holdings_file_with_title_rows(tmp_path):
    import pandas as pd

    from fnolab.portfolio import review

    rows = [["Equity Holdings Statement", None, None, None], [None] * 4, ["Client ID", "AB1234", None, None], [None] * 4,
            ["Symbol", "ISIN", "Quantity Available", "Average Price"],
            ["RELIANCE", "INE002A01018", 10, 1250.5], ["INFY-EQ", "INE009A01021", 5, 1500]]
    f = tmp_path / "holdings.xlsx"
    pd.DataFrame(rows).to_excel(f, header=False, index=False)
    raw = review.read_holdings_file(f, f.name)
    m = review.guess_columns(raw)
    assert m == {"symbol": "Symbol", "qty": "Quantity Available", "avg_price": "Average Price"}
    h = review.normalise(raw, m)
    assert list(h["symbol"]) == ["INFY", "RELIANCE"] and list(h["qty"]) == [5, 10]
