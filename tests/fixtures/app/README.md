# Example files for the web page

The first three published forecasts (`forecasts/`, evenings of 19.–21.12.2026) and one monitoring report (`monitoring/report.json`, 22.12.2026), copied from the bucket `gs://lake-geneva-temp-data` or made by `monitoring/served.py`. The two folders have the same names as in the bucket. Public measurements and version names only, no key, nothing personal.

The page reads this folder instead of the bucket when `LAKEGENEVA_APP_DATA` names it:

```
docker build -f Dockerfile.app -t lake-geneva-page .
docker run --rm -p 8080:8080 -e LAKEGENEVA_APP_DATA=/files -v "${PWD}/tests/fixtures/app:/files:ro" lake-geneva-page
```

Then open http://localhost:8080. Two things look different from the real page: the example forecasts are old, so the page says that there is no newer one, and the publication time is the time the files were written on this machine.

`check_page.py` runs the page without a browser and checks its headline (CI, inside the image, and `tests/test_app_page.py`).
