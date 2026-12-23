# Weather Data Analysis and Prediction

Estimate next month's mean temperature using recent weather and the annual seasonal cycle.

## Data

Nottingham Castle monthly mean air temperature series (R datasets, nottem). The source records Fahrenheit. The bundled CSV uses Celsius. [Documentation](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/nottem.html) · [Source CSV](https://vincentarelbundock.github.io/Rdatasets/csv/datasets/nottem.csv)

The analysis covers 240 consecutive monthly observations from January 1920 to December 1939.

## Method

Linear regression uses previous_month, previous_year, season_sin, season_cos. After removing the initial lag window, the earliest 182 observations form the training set. The final 46 observations form the chronological test set. Each one-step prediction can use observations from earlier test months. Model coefficients remain fixed throughout testing. The baseline predicts the same month of the preceding year.

## Results

| Method | Mean absolute error (°C) | Root mean squared error (°C) |
|---|---:|---:|
| regression | 0.975 | 1.230 |
| baseline | 1.226 | 1.632 |

The regression method had the lower average absolute error over this test period.

After refitting on the full archive, the forecast for January 1940 is 2.86 °C.
Monthly averages peak in month 7 (16.61 °C) and reach their minimum in month 2 (3.99 °C).

![Historical predictions and observations](holdout.png)

## Scope

Results describe one historical series and one holdout period. Error can change across locations, companies and time periods.

## Run from this project folder

```sh
python -m pip install -r requirements.txt
python analysis.py
```
