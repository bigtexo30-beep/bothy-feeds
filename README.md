# Bothy Board data feeds

The two scheduled jobs that feed the [Bothy Board](https://signalglow.co.uk) service with forecasts:

- `tools/ukv/ukv_job.py`: Met Office UKV 2 km and global 10 km forecasts (AWS Open Data, CC BY-SA 4.0)
  for each place, at several heights, sent to the Bothy Worker. Also the chance of rain from the Met Office
  Blended Probabilistic Forecast (gridded probabilities, AWS Open Data, CC BY-SA 4.0).
- `tools/marine/marine_job.py`: Copernicus Marine North-West Shelf waves and sea temperature
  ("Generated using E.U. Copernicus Marine Service Information").

They run on GitHub Actions (`.github/workflows/ukv.yml`), started by the Worker. The secrets they need
(`INGEST_TOKEN`, `COPERNICUSMARINE_SERVICE_USERNAME`, `COPERNICUSMARINE_SERVICE_PASSWORD`) are repository
secrets and never appear in the code or the logs.

This repository is a published copy: the code is kept and changed in SignalGlow's private repository and
copied here. Pull requests aren't taken.

Copyright © SignalGlow. All rights reserved. The data the jobs read keeps its own licence (above).
