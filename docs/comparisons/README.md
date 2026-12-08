# Animated LSTM comparisons

These animations come directly from the Pygame comparison renderer and the
committed held-out CSV pairs in `learning/examples/`. No vehicle motion is drawn
by hand. Both sides use the same five-state integration, origin and time axis.

| Animation | Source episode | Selection | Final position error |
|---|---|---|---:|
| `left_turn.gif` | `543_left_turn_045.csv` | Median-ranked test run for this family | 1.15 m |
| `slalom.gif` | `197_slalom_016.csv` | Median-ranked test run for this family | 0.68 m |
| `worst_coast.gif` | `085_accelerate_coast_007.csv` | Worst held-out endpoint drift | 9.57 m |

Green is integrated ground truth and orange is the LSTM output. The animations
contain each complete ten-second recording at real-time playback, plus about
1.2 seconds holding its final state. GIFs are encoded at 6 fps; source CSVs are
sampled at 50 Hz. This frame rate is for display only.

## Reproduce

From the repository root, with Pygame and FFmpeg installed, export a chosen case:

```sh
SDL_VIDEODRIVER=dummy python viz/compare_lstm.py \
  --examples learning/examples --start-case 8 \
  --export-frames /tmp/left_turn_frames --export-fps 10
```

The export directory must not already exist. For the committed case set sorted
by final position error, indices 8, 4 and 12 select left turn, slalom and worst
coasting respectively. The renderer exports PNGs without real-time delays.

```sh
ffmpeg -framerate 10 -i /tmp/left_turn_frames/%04d.png \
  -filter_complex '[0:v]fps=6,scale=1008:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle' \
  -loop 0 left_turn.gif
```

The GIF export does not alter model outputs or trajectories. Aggregate test
metrics, including large-error cases, remain available in `learning/trained/`.
