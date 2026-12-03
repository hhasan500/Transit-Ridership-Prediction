# Predicting Hourly Interstate Traffic Volume

Run `pip install -r requirements.txt`, then `python experiments.py` or open Traffic_Experiments.ipynb and Run All. The script downloads the official dataset if absent. Alternatively download and extract the CSV.gz from https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume and place it beside the script.

Source: Hogue, J. (2019). Metro Interstate Traffic Volume. UCI Machine Learning Repository. https://doi.org/10.24432/C5X60B (CC BY 4.0).

The experiment uses observed hourly westbound I-94 vehicle counts, not transit passengers. Duplicate timestamps are aggregated, implausible temperature/rain observations are excluded when no valid hourly value remains, and calendar variables are one-hot encoded. The last 20% of cleaned hours are held out; the final 20% of training hours are used for tuning. Weather is contemporaneous, not a forecast. Missing hours are not imputed.

Outputs: cleaned data, experiment log, predictions, feature importance and three plots in results/. All 17 configurations were run on the included real dataset. Results and the revised PDF report are included. Notebook outputs were populated from the equivalent executed Python script.
