# Operations

## Run the API
```powershell
$env:PYTHONPATH = "src"
uvicorn neurograph.api.app:app --port 8000
```
Open http://localhost:8000/docs. Endpoints:
- `GET /health`: service status and developer name.
- `GET /results/{name}`: a saved result bundle from `results/`.
- `GET /forecast/AAPL?model=ridge`: next-business-day forecast. Refused with HTTP 409 when the local data is
  more than 5 days old, because a forecast for a day that has already passed cannot be a live forecast.
- `GET /monitoring/AAPL?model=ridge`: summary of reconciled forecasts.

## Refresh data and retrain
1. Download fresh data (needs internet and Yahoo access): `python scripts/download_data.py`.
2. Retrain: `python scripts/retrain.py --ticker AAPL`. Results go to `results/history/` with a timestamp.

## Scheduling on Windows (Task Scheduler)
1. Open Task Scheduler, choose **Create Task**.
2. Trigger: weekly, for example Saturday 09:00.
3. Action: start a program. Program: the full path to `.venv\Scripts\python.exe`.
   Arguments: `scripts\retrain.py --ticker AAPL`. Start in: the project folder.
4. Tick **Run whether user is logged on or not** if the machine is always on.

This project does not run a server-side scheduler. Scheduling depends on the machine where it is set up.

## Monitoring
- Each live forecast is stored in `data/monitoring/predictions.sqlite` with the time it was issued.
- A forecast is reconciled with the realised return once that day's close is available.
- Feature drift (PSI) is shown in the dashboard's Monitoring tab.
- Retraining is not automatic. Review the history and the monitoring summary before changing models.
