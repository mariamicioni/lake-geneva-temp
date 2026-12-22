"""The public web page: tomorrow's water temperature, and how good the forecasts were (MS4).

It shows three things, all read from the files the pipelines wrote (app/reader.py):
  1. the newest published forecast (MS3 editorial point E1),
  2. the forecasts of the last days next to the measured temperatures,
  3. the monitoring: the error of the model and of persistence on the same days (B2), and
     how many forecasts came on time (A1).

    uv run streamlit run src/lakegeneva/app/page.py      # http://localhost:8501
"""
# Based on the documentation inside the packages Streamlit 1.69 (st.metric, st.altair_chart,
# st.cache_data) [19] and Vega-Altair 6.4 (the chart) [20], see README.md.

import datetime as dt  # dates and times

import altair as alt  # the chart (Streamlit brings this package)
import pandas as pd  # the tables behind the chart and the table view
import streamlit as st  # the web page

from lakegeneva.app import reader  # the forecasts and the report

REPOSITORY = "https://github.com/mariamicioni/lake-geneva-temp"
MLFLOW = "https://dagshub.com/mariamicioni/lake-geneva-temp.mlflow"
# Blue for what was measured, orange for what was forecast, everywhere on the page. This
# pair stays different for people with a colour vision deficiency.
# The names are short, so the legend fits on a phone.
MEASURED, FORECAST = "Measured", "Forecast"
COLOURS = {MEASURED: "#257de0", FORECAST: "#f47230"}
# The model has two parts (common/winter_policy.py): which one answered, in plain words.
PARTS = {"full": "water and weather", "water_only": "winter part, water only"}
# The chart shows this many calendar days, the newest forecast day included.
CHART_DAYS = 30
# The bucket is asked at most every 5 minutes, however many people open the page. The
# forecast changes once a day, so nobody misses anything.
CACHE_SECONDS = 300


@st.cache_data(ttl=CACHE_SECONDS, show_spinner="Reading the newest forecast ...")
def load() -> tuple[list[reader.Forecast], list[str], reader.Report | None]:
    """The forecasts, the names of broken files and the report. An error is not cached: the next visit tries again."""
    files = reader.open_files()
    forecasts, broken = reader.read_forecasts(files)
    return forecasts, broken, reader.read_report(files)


def long_day(day: dt.date) -> str:
    """Wednesday, 23 December 2026 (without a zero in front of the day)."""
    return f"{day:%A}, {day.day} {day:%B %Y}"


def when(target: dt.date, today: dt.date) -> str:
    """"Tomorrow", "Today", or nothing for another day: the page must not call an old forecast "tomorrow"."""
    return {1: "Tomorrow, ", 0: "Today, "}.get((target - today).days, "")


def chart_data(forecasts: list[reader.Forecast], report: reader.Report | None) -> pd.DataFrame:
    """One line per point of the chart: the day, the temperature and which of the two series it is."""
    means = report.means if report else {}
    # 30 calendar days, counted back from the newest day of either series. The report
    # holds the newest 30 measured days: with a gap they reach further back, and the first
    # version showed 33 days under the title "The last 30 days" (review of 22.12.2026).
    newest = max([*means, *(f.target_day for f in forecasts)], default=dt.date.min)
    first = newest - dt.timedelta(days=CHART_DAYS - 1) if newest > dt.date.min else newest
    means = {day: mean for day, mean in means.items() if day >= first}
    # Every calendar day from the first to the last measured one. A day without a real mean
    # (for example 17.12.2026, too few readings) gets an empty value, so the line has a
    # gap there. Without this, the line would be drawn across the missing day as if it
    # had been measured (seen on the first screenshot, 22.12.2026).
    all_days = pd.date_range(min(means), max(means)).date if means else []
    points = [(day, means.get(day), MEASURED) for day in all_days]
    points += [(f.target_day, f.forecast, FORECAST) for f in forecasts if f.target_day >= first]
    data = pd.DataFrame(points, columns=["day", "temperature", "series"])
    # The mean of a day stands at its noon. This also keeps the date right for a visitor
    # in another time zone: midnight in Switzerland is still "yesterday" in America.
    data["noon"] = pd.to_datetime(data["day"]) + pd.Timedelta(hours=12)
    data["date"] = [f"{day:%a} {day.day} {day:%b %Y}" for day in data["day"]]
    return data


def chart(data: pd.DataFrame) -> alt.LayerChart:
    """Measured temperatures as a line, the published forecasts as points."""
    colour = alt.Color(
        "series:N",
        scale=alt.Scale(domain=list(COLOURS), range=list(COLOURS.values())),
        legend=alt.Legend(title=None, orient="top", labelLimit=400),
    )
    base = alt.Chart(data).encode(
        x=alt.X("noon:T", title=None, axis=alt.Axis(format="%-d %b", grid=False, labelOverlap=True, tickCount=5)),
        # zero=False: the axis does not start at 0 °C, otherwise all winter days would be
        # one flat line at the top. Allowed for a line; a bar would have to start at 0.
        y=alt.Y("temperature:Q", title="Water temperature (°C)", scale=alt.Scale(zero=False, nice=True), axis=alt.Axis(format=".1f")),
        color=colour,
        tooltip=[
            alt.Tooltip("date:N", title="Day"),
            alt.Tooltip("series:N", title="Series"),
            alt.Tooltip("temperature:Q", title="Temperature (°C)", format=".2f"),
        ],
    )
    line = base.transform_filter(alt.datum.series == MEASURED).mark_line(strokeWidth=2, strokeJoin="round")
    # Small dots on the line, so that a single day can be pointed at and a gap is visible.
    dots = base.transform_filter(alt.datum.series == MEASURED).mark_circle(size=35, opacity=1)
    points = base.transform_filter(alt.datum.series == FORECAST).mark_point(
        size=110, filled=True, shape="diamond", opacity=1, stroke="white", strokeWidth=1.5
    )
    # A large invisible circle on every point: a finger or a mouse does not have to hit the
    # small mark exactly to see the values.
    touch = base.mark_circle(size=500, opacity=0)
    return alt.layer(line, dots, points, touch).properties(height=320)


def day_table(report: reader.Report) -> pd.DataFrame:
    """The days of the live window as a table, newest first: forecast, measured, and both errors."""
    days = pd.DataFrame(report.days, columns=["target_day", "status", "forecast", "persistence", "label"])
    # astype(float): a day without a value (None) becomes an empty number.
    days = days.astype({"forecast": float, "persistence": float, "label": float})
    return pd.DataFrame(
        {
            "Day": days["target_day"],
            "Forecast (°C)": days["forecast"],
            "Measured (°C)": days["label"],
            "Error of the model (°C)": (days["forecast"] - days["label"]).abs(),
            "Error of persistence (°C)": (days["persistence"] - days["label"]).abs(),
            "Status": days["status"],
        }
    ).sort_values("Day", ascending=False)


def show_forecast(forecast: reader.Forecast, time: dt.datetime) -> None:
    """The headline: the newest forecast, for which day, and where it comes from."""
    today = time.date()
    with st.container(border=True):
        change = forecast.forecast - forecast.last_reading
        st.metric(
            f"{when(forecast.target_day, today)}{long_day(forecast.target_day)}",
            f"{forecast.forecast:.1f} °C",
            # No green or red: warmer water is not "good" or "bad" news.
            # Short, because a phone cuts this line off; the reading itself is in the text below.
            f"{change:+.1f} °C from the last reading",
            delta_color="off",
        )
        published = forecast.published.astimezone(reader.TIMEZONE)
        st.caption(
            f"The mean water temperature of the whole day. The last reading before 18:00 was {forecast.last_reading:.1f} °C. "
            f"Published on {published:%d.%m.%Y at %H:%M} Swiss time "
            f"by model version {forecast.model_version} ({PARTS.get(forecast.part, forecast.part)}), data version {forecast.data_tag}."
        )
    if forecast.target_day < today:
        st.warning("There is no newer forecast. The evening job did not publish one, so this number is for a day that is over.")
    elif forecast.target_day == today:
        st.info("The forecast for tomorrow comes this evening: usually soon after 20:00, at the latest before midnight.")


def show_monitoring(report: reader.Report, time: dt.datetime) -> None:
    """The error of the published forecasts next to persistence, and the punctuality."""
    if report.stale or reader.report_age(report, time) > reader.REPORT_MAX_AGE:
        made = report.made.astimezone(reader.TIMEZONE)
        st.warning(f"These numbers are not up to date (last report: {made:%d.%m.%Y at %H:%M}, newest data: {report.newest_data}).")
    model, persistence = report.mae_model, report.mae_persistence
    columns = st.columns(3)
    # border=True: three tiles of the same height, side by side (below each other on a phone).
    columns[0].metric("Mean error of the forecasts", "no day yet" if model is None else f"{model:.2f} °C", border=True)
    columns[1].metric("Mean error of persistence", "no day yet" if persistence is None else f"{persistence:.2f} °C", border=True)
    # The window is named on the tile. It is not the one of the promise count A1 in
    # docs/ms4_summary.pdf (fixed: the evenings 21.12.2026 to 03.01.2027), so the two
    # numbers can differ and must not look like the same one (review of 22.12.2026).
    since = f"since {report.first_evening:%d.%m.%Y}" if report.first_evening else "so far"
    columns[2].metric(f"On time {since}", f"{report.on_time} of {report.counted}", border=True)
    scored = report.scored
    st.caption(
        "Mean absolute error (MAE) of the last 14 forecast days, both on the same days. "
        f"Days with a measured temperature: {scored} of {len(report.days)}. "
        'Persistence is the simplest forecast: "tomorrow will be like the last reading before 18:00". '
        "The model is useful only if its error is smaller. "
        "On time: evenings with a forecast before midnight, whoever started the run, at most the last 14. "
        f"The scheduler in Google Cloud (running since 21.12.2026) published {report.by_scheduler} of the {report.on_time} on time."
    )
    # Said openly while it is true: the first forecast was published on 19.12.2026.
    if scored < 14:
        st.info(f"Only {scored} {'day has' if scored == 1 else 'days have'} a measured temperature so far. That is too few to judge the model.")


def main() -> None:
    st.set_page_config(page_title="Lake Geneva water temperature", page_icon="🌊", layout="centered")
    st.title("Lake Geneva water temperature")
    st.write("A forecast every evening for the next day at Geneva, where the lake flows into the Rhône (BAFU station 2606). For swimmers and paddlers.")
    try:
        forecasts, broken, report = load()
    except Exception as problem:  # the bucket does not answer: a clear sentence instead of an error page
        print(f"cannot read the files: {type(problem).__name__}: {problem}", flush=True)
        st.error("The forecasts cannot be read at the moment. Please try again in a few minutes.")
        return
    time = reader.now()
    if forecasts:
        show_forecast(forecasts[-1], time)
    else:
        st.error("There is no published forecast to show.")
    if broken:
        st.warning(f"{len(broken)} forecast file(s) could not be read and are not shown.")

    data = chart_data(forecasts, report)
    if len(data):
        st.subheader("The last 30 days")
        st.altair_chart(chart(data), width="stretch")
        st.caption("Mean temperature of each day. Each forecast was published on the evening before its day. A gap means too few measurements.")

    st.subheader("How good are the forecasts?")
    if report is None:
        st.warning("The report about the last forecasts is not available at the moment.")
    else:
        show_monitoring(report, time)
        table = day_table(report)
        if len(table):
            # The same numbers as text, for screen readers and for checking.
            with st.expander("The last 14 forecast days as a table"):
                formats = {name: st.column_config.NumberColumn(format="%.2f") for name in table.columns if "°C" in name}
                st.dataframe(table, hide_index=True, column_config=formats | {"Day": st.column_config.DateColumn(format="DD.MM.YYYY")})

    st.divider()
    st.caption(
        "Student project (MLOps HS26, Lucerne University of Applied Sciences and Arts). Not an official forecast: do not use it for "
        f"decisions about safety. [Code]({REPOSITORY}) · [Models and experiments]({MLFLOW}) · Water data: Federal Office for the "
        "Environment (BAFU) · Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0)"
    )


# Streamlit runs this file as a script, so __name__ is "__main__" there. An import (the
# tests) only loads the functions.
if __name__ == "__main__":
    main()
