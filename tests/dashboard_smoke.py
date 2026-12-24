"""Exercise the local dashboard after preparing data and training the model."""
from pathlib import Path

from streamlit.testing.v1 import AppTest


def metrics(app):
    assert not app.exception, app.exception
    values = [metric.value for metric in app.metric]
    assert len(values) == 4, values
    return values


def main():
    path = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
    app = AppTest.from_file(str(path), default_timeout=90).run()
    overview = metrics(app)

    app.radio[0].set_value("Cost simulator").run()
    metrics(app)
    app.slider[0].set_value(1).run()
    metrics(app)
    app.slider[1].set_value(0.5).run()
    metrics(app)

    app.radio[0].set_value("Exposure patterns").run()
    population = metrics(app)
    app.slider[0].set_value((2, 2)).run()
    filtered = metrics(app)
    assert int(filtered[0].replace(",", "")) < int(population[0].replace(",", ""))

    app.radio[0].set_value("Executive overview").run()
    assert metrics(app) == overview, "Scenario controls changed the fixed test results"
    print("All three views passed. The held-out overview stayed fixed.")


if __name__ == "__main__":
    main()
