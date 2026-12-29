"""PSA data pipeline: ingest -> validate -> transform -> store.

One module per step, joined up in `run.py`:
- `ingest`    download PSA's raw responses and keep each version unchanged
- `validate`  check the numbers; any failed check stops the run before anything is stored
- `transform` turn the raw responses into tidy tables and the ground-truth table
- `store`     publish the checked tables and append changed values to the history file

Run it with `cropyield psa-pipeline`.
"""
