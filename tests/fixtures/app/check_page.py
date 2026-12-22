"""Check that the web page shows the saved example forecast, with Streamlit but without a browser.

Run inside the page's Docker image by CI (.github/workflows/ci.yml) and by
tests/test_app_page.py, so both apply the same rules:

    LAKEGENEVA_APP_DATA=<this folder> python check_page.py <path of page.py>
"""
# Why more than the health address of the server: Streamlit answers "ok" there as soon as
# the server runs, also if the page itself stops with an error (a missing package, a
# wrong file name). So the page is run once and its headline is read.

import datetime as dt  # the evening the example files are from
import sys  # the path of the page from the command line

from streamlit.testing.v1 import AppTest  # runs a Streamlit page inside Python

from lakegeneva.app import reader  # the clock of the page

if __name__ == "__main__":
    # The example files are from the evening of 21.12.2026, so the clock is set to it.
    reader.now = lambda: dt.datetime(2026, 12, 21, 21, 0, tzinfo=reader.TIMEZONE)
    page = AppTest.from_file(sys.argv[1], default_timeout=60).run()
    if page.exception:
        raise SystemExit(f"the page stopped with an error: {page.exception[0].value}")
    if page.error:
        raise SystemExit(f"the page shows an error: {page.error[0].value}")
    shown = {metric.label: metric.value for metric in page.metric}
    # The published forecast of 21.12.2026 (8.4987 °C), and the report next to it.
    if shown.get("Tomorrow, Tuesday, 22 December 2026") != "8.5 °C" or "Mean error of the forecasts" not in shown:
        raise SystemExit(f"the page does not show the example forecast: {shown}")
    print(f"page OK: {shown}")
