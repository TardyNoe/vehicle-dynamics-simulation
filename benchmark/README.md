# Speed benchmark

Time to simulate one 40-second BMW drive, PyChrono against the LSTM, on an Apple M3 MacBook Air with one CPU thread. Each of three test drives from `datasets/bmw_40s_combinations` is run three times; `benchmark.json` reports the medians.

| | Median time | Times real time |
| --- | ---: | ---: |
| PyChrono (500 Hz physics) | 7.62 s | 5.3× |
| LSTM (50 Hz) | 0.048 s | 837× |

The LSTM is 159 times faster. Timings vary with the machine and its load.

```sh
conda activate vehicle-sim
python benchmark/chrono_speed.py     # PyChrono timings, writes chrono_raw.json
python benchmark/lstm_speed.py       # LSTM timings on the same drives, writes benchmark.json
```
