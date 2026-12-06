# Launch charts

Scripts that build the benchmark graphics in `assets/charts/`.

```bash
pip install matplotlib pillow
python3 tools/launch_charts/src/make_launch_charts.py
python3 tools/launch_charts/src/make_pipeline_chart.py
```

The scripts read the fonts in `fonts/` (Manrope and DM Mono) and the Kalaris Labs wordmark in `assets/brand/`. The comparison charts also draw each company's logo from `tools/launch_charts/logos/<name>.img`. Those third-party marks are not stored in this repository: download them from each company's own brand or press page and save them under the names the `logo()` function expects before rebuilding the comparison charts.
