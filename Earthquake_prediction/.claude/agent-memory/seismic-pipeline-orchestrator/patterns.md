# IU.TATO IRIS Data Availability Patterns

## Confirmed Available Dates (HHZ at 12:00:00 UTC, 10-min probe)
All produce ~360,000 samples per channel unless noted.

### 2017
| Date | Samples (HH1/HH2/HHZ) | Notes |
|------|----------------------|-------|
| 2017-02-05 | ~22k / ~22k / ~22k | Short window, gappy |
| 2017-02-22 | ~25k / ~25k / ~25k | Short window, gappy |
| 2017-02-24 | 360k / 360k / 360k | Full continuous |
| 2017-08-14 | 360k / 360k / 360k | Full |
| 2017-08-15 | 360k / 360k / 360k | Full |
| 2017-08-16 | 360k / 360k / 360k | Full |
| 2017-08-17 | 360k / 360k / 360k | Full |
| 2017-08-18 | 360k / 360k / 360k | Full |
| 2017-08-19 | 360k / 360k / 360k | Full |
| 2017-08-27 | ~107k / ~107k / ~107k | Partial |
| 2017-08-28 | 360k / 360k / 360k | Full |
| 2017-08-29 | 360k / 360k / 360k | Full |
| 2017-09-25 | 360k / 360k / 360k | Full |
| 2017-09-30 | 360k / ~178k / 360k | HH2 partial |
| 2017-10-01 | ~9k / ~9k / ~9k | Very short, gappy |
| 2017-10-06 | ~360k / ~360k / ~360k | Near-full |
| 2017-10-07 | 360k / 360k / 360k | Full |
| 2017-10-08 | ~358k / ~360k / ~360k | Near-full |
| 2017-10-13 | ~360k / ~358k / ~360k | Near-full |

### 2018
| Date | Notes |
|------|-------|
| 2018-02-07 | ~333k — partial (missing ~8%) |
| 2018-03-15 | Not tested in batch |
| 2018-09-21 | Not tested in batch |
| 2018-09-24 | Not tested in batch |
| 2018-12-11 | Not tested in batch |
| 2018-12-26 | Not tested in batch |

## Confirmed Unavailable Years for Continuous Noise (HTTP 204 throughout)
- 2013, 2014, 2015, 2019

## 2023 Event Data (CONFIRMED AVAILABLE via earthquake catalog search)
- 5 event directories produced from M5.5-7.5 search within 500 km of IU.TATO, 2023-01-01 to 2023-12-31
- 2023-05-11 M5.8 (391.7 km), 2023-07-08 M5.6 (337.5 km), 2023-09-18 M6.3 (412.4 km)
- 2023-10-16 M5.7 (408.6 km), 2023-10-23 M5.9 (154.2 km)
- All 5 events produced 3 channels (HH1/HH2/HHZ). No HTTP 204 errors.
- Sample counts: 25k-595k per channel (2023-07-08 M5.6 produced ~595k — very long S-wave coda)
- Note: "2023 unavailable" previously referred to continuous noise probes; event-triggered waveforms ARE available

## 2020-2021 Event Data (CONFIRMED AVAILABLE via earthquake catalog search)
- 9 event directories produced from M5.5-7.5 search within 500 km of IU.TATO, 2020-01-01 to 2021-12-31
- 2020-12-10 M6.1, 2021-03-02 M5.5, 2021-03-26 M5.9, 2021-04-18 M5.9, 2021-04-18 M5.8
- 2021-05-03 M5.5, 2021-08-04 M5.8, 2021-10-24 M6.2, 2021-12-26 M5.9
- All 9 events produced 3 channels (HH1/HH2/HHZ). No HTTP 204 errors encountered.
- Sample counts vary widely: 25k (small/distant events) to ~990k (close M6.1 long coda)
- Contrast: 2019 continuous noise data was unavailable (HTTP 204); 2020-2021 event-triggered waveforms ARE available

## 2016 Event Data (CONFIRMED AVAILABLE via earthquake catalog search)
- 9 event directories produced from M5.5-7.5 search within 500 km of IU.TATO
- 2016-01-19 M5.6, 2016-02-02 M5.7, 2016-02-05 M6.4, 2016-04-27 M5.5
- 2016-05-12 M5.8, 2016-05-12 M5.7, 2016-05-31 M6.4, 2016-06-23 M5.8, 2016-10-06 M5.8
- Note: "2016 unavailable" previously referred to continuous noise data (HTTP 204 for noise probes)
  Event-triggered waveforms ARE available for 2016 via earthquake catalog queries

## Strategy for Getting 360k Samples
Use 2017-08-14 through 2017-08-19 and 2017-08-28, 2017-08-29, 2017-09-25 first — these reliably produce full 360k windows.
