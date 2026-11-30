# Tests

`test_analysis.py` uses small synthetic pandas DataFrames. It does not load the
full STEAD archive, so tests are fast and verify only basic parsing and metric
behavior.

Run from the repository root:

```powershell
.venv\Scripts\python -m pytest -q
```
