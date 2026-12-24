"""Run from the project root with either the portfolio snapshot or local artifacts."""
from pathlib import Path

from streamlit.testing.v1 import AppTest


def main():
    path = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
    app = AppTest.from_file(str(path), default_timeout=90)

    def check():
        app.run()
        assert not app.exception and not app.error, (app.exception, app.error)
        return [m.value for m in app.metric]

    def click(label):
        next(b for b in app.button if b.label == label).click()
        return check()

    overview = check()
    assert overview == ["10,726.93", "72.6%", "72 / 95", "1"], overview
    assert len(app.get("plotly_chart")) == 1
    for choice, count in [("Missed fraud", 23), ("False alarms", 1), ("Alerts", 73)]:
        app.selectbox[0].set_value(choice)
        check()
        cases = app.dataframe[-1].value
        if "Amount band" in cases:
            assert cases[choice].sum() == count
        else:
            assert len(cases) == count
    print("Overview passed")

    full = click("Exposure patterns")
    assert full == ["283,726", "473", "0.167%", "58,591.39"]
    for window, size in [("First 24 hours", "144,236"), ("Second 24 hours", "139,490")]:
        app.selectbox[0].set_value(window)
        assert check()[0] == size
    assert click("Reset filters") == full
    app.slider[0].set_value((2, 2))
    assert check()[:2] == ["3,308", "48"]
    app.slider[1].set_value((25000, 25001))
    assert check() == [] and app.info
    assert click("Reset filters") == full
    print("Exposure passed")

    initial = click("Cost simulator")
    assert initial == ["8,113.49", "80.6%", "80 / 94", "3"]
    app.slider[0].set_value(1)
    assert check()[2:] == ["84 / 94", "88"]
    app.slider[1].set_value(.5)
    assert check()[3] == "6"
    assert click("Reset scenario") == initial
    assert app.slider[1].value == .895
    print("Simulator passed")

    assert click("Model performance") == ["98.6%", "75.8%", "0.814", "0.968"]
    assert len(app.dataframe[0].value) == 4
    assert app.dataframe[1].value.values.tolist() == [[56648, 3], [14, 80]]
    assert app.dataframe[2].value.values.tolist() == [[56650, 1], [23, 72]]
    for mode in ["Score direction", "One caught fraud", "Feature importance"]:
        app.selectbox[0].set_value(mode)
        check()
    print("Performance passed")
    click("Methodology")
    assert app.dataframe[0].value.Rows.sum() == 283726
    assert click("Executive overview") == overview
    print("Methodology and fixed test policy passed")


if __name__ == "__main__":
    main()
