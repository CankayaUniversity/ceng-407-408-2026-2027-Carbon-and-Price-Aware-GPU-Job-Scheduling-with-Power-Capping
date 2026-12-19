# Measurement Protocol

This protocol fixes how CO₂RE measures the energy of a GPU job, so that results from different days and different computers can be compared and combined. It applies to every clock sweep with `scripts/sweep.py` and to every single run with `scripts/measure_run.py`. Reasons and past problems are given in brackets.

## 1. Setup

| Item | Requirement |
|-|-|
| Wall meter | Shelly Plug M Gen3 (or a plug with the same local `Switch.GetStatus` API), on the same Wi-Fi as the computer. Its address is always given as `--plug-ip`, never written into a file. |
| GPU telemetry | NVML (`nvidia-ml-py`), read by the scripts once per second. No other monitoring tool may poll the GPU during a run. *(Extra NVML polling kept the GPU awake and added 32 W at idle on the second laptop.)* |
| GPU setting | clock lock with `nvidia-smi -lgc <MHz>,<MHz>`; `sweep.py` checks that the lock works and resets it (`-rgc`) at the end. Needs a PowerShell window opened as administrator. |
| Language model | llama.cpp build b11960, Qwen3.5-9B Q4_K_M, all layers on the GPU, started once before the sweep: `llama-server -m <MODEL_PATH> -ngl 99 -c 4096 --parallel 1 --seed 42 --jinja --host 127.0.0.1 --port 8080` |
| Device id | a neutral id per computer (`pc-1`, `pc-2`, …). No computer model names in file names or logs. |

**On a new computer**, check three things once before the first sweep:
- **Idle with and without NVML.** Measure idle twice, once while NVML is read every second and once without it. If the two differ, NVML keeps the GPU awake on that computer: measure idle without NVML and use that value instead of the `idle1` phase. *(On the second laptop NVML polling raised idle from about 28 W to 60 W, which would make `above_idle_wh` far too small.)*
- **Clocks.** Run one job at full speed and read its mean GPU clock. Lock only clocks below it; a lock above the full-speed clock gives the same result as `full`. *(The second laptop's GPU runs at about 1450 MHz at full speed because of its power limit, so 1800 and 2100 MHz are not useful there.)*
- **Model.** If Qwen3.5-9B Q4_K_M does not fit in the GPU memory, use a smaller model of the same family (e.g. Qwen3.5-4B Q4_K_M) and write it in the notes and the job description. Results of different models are not compared directly.

## 2. Before a sweep

**Computer**
- On mains power; battery full or not charging. *(A charging battery added about 40 W on the second laptop.)* If unsure, run `plug_check.py --plug-ip <IP>`; it logs the battery state. `measure_run.py` also logs the battery every second and warns after a run in which the battery was charging or discharging; `sweep.py` leaves such a run pending, so it is repeated.
- Power plan fixed and the same for the whole sweep (note which).
- Screen brightness fixed; adaptive brightness off; "turn off screen" and "sleep" set to **Never**. *(A dimmed screen lowered the rest of the system by about 5 W and invalidated a whole sweep.)* `sweep.py` and `measure_run.py` also keep Windows awake with the screen on while they run; the settings are still made, as a second safeguard.
- Browser closed; cloud sync and Windows updates paused; no other programs started during the sweep. *(A browser on the GPU raised idle power to about 41 W.)*
- Wi-Fi stays on: the plug is read over the local network. With sync and updates paused, the network stays quiet.
- Clock synchronised with internet time (NTP), so that logs from different devices line up.

**Room and timing**
- Start in the morning or at night. *(In a warm afternoon the cool-down below 50 °C can take hours.)*
- Note the start time and room conditions in the sweep notes (see 5).

**Plug and server**
- Plug reachable: `curl.exe -s "http://<IP>/rpc/Switch.GetStatus?id=0"` returns a JSON with `"apower"`.
- llama-server running and listening; the task command works on the development file (`--limit 5`).

## 3. Sweep design

- **Settings:** locked clocks `900 1200 1500 1800 2100` MHz and unlocked `full`. Another computer uses the clocks below its own full-speed clock (see *On a new computer*), with `full` always included.
- **Repeats:** 3 per setting, in a shuffled order with seed 42 (`sweep.py` writes the order into the plan file). *(Warm-up and room temperature then do not pile up on one setting.)*
- **Same work in every run:** one complete task file, or a fixed number of matrix multiplications.
- **Plan file:** a new name for every sweep (`<task>_plan.csv`; a repeat gets `_v2`). Running the same command again resumes an interrupted sweep.

## 4. What one sweep does

1. **Control run:** a fixed matrix job (1,990 multiplications, full speed) compared with its reference energy, limit ±5%. The reference of the first computer is 4.74 Wh; a new computer sets its own as the median of three control runs on a quiet day. The sweep starts only if the control run passes. **Do not use `--force`:** find the cause instead.
2. **Warm-up run** (LLM jobs only): one full run that is not used.
3. **Each run:** cool down until the GPU is below 50 °C → 30 s idle → load → 30 s idle, logged once per second as phases `cool`, `idle1`, `load`, `idle2`.

## 5. During a sweep

- Do not touch the computer, the screen or the plug. No remote commands on the measuring computer.
- Write every disturbance into a short notes file next to the logs: time, what happened (e.g. "22:30 screen dimmed", "23:05 fan noise changed").

## 6. When a run or sweep is not used

| Case | Rule |
|-|-|
| Log gap > 5 s (missing rows) | run dropped automatically by `analyze_sweep.py`; repeat that run |
| Plug missed readings > 5 s in a row | last value is held; keep the run if its energy is within the spread of the other repeats, and report it *(5 of 54 LLM task runs, longest gap 33 s)* |
| The job does not finish (the command fails, or the GPU temperature limit stops the matrix job early) | `measure_run.py` exits with code 4 and does not add the run to `runs.csv` (its log file is kept); `sweep.py` stops and leaves the run pending; find the cause in the command log and run the same command again |
| Control run fails | no sweep; find the cause (battery, background program, room) and run it again |
| Output differs from the full-speed reference | the run is not comparable; investigate before using the sweep |
| Known disturbance during the sweep (screen, program, power plan) | repeat the **whole sweep** in one session with a new plan file; keep the old raw files and document why they are excluded |

**Data recorded before this protocol** (before December 2026, e.g. the second laptop's first tests) has no control run and no cool-down. It is kept, exported in the same file format where possible, and marked as such in the README of its folder.

## 7. After a sweep

1. Move `run_*.csv`, `command_*.log` and the plan file into `data/raw/sweeps/`.
2. Append only the new rows of `runs.csv` and `control_history.csv` to the copies in `data/raw/sweeps/` (no second header, never overwrite).
3. Check that every `done` row of the plan has its `run_<run_id>.csv`.
4. `python scripts/analyze_sweep.py --folder data/raw/sweeps --plan <plan> --prefix <task> --out-dir results --job-name "<description>"`
5. For LLM tasks: check that every output equals the full-speed reference (`results/<task>_output_check.csv`).
6. Add the new task to the `JOBS` list in `scripts/build_job_profile.py`, then rebuild `results/job_profile.csv` with `python scripts/build_job_profile.py`. `above_idle_wh` uses the idle power of that sweep (`idle_w`, GPU unlocked), not a fixed value.
7. Commit raw data and results separately (see CONTRIBUTING).

## 8. Files that must match across computers

| File | Columns |
|-|-|
| `run_<run_id>.csv` | `ts_utc, device, label, phase, wall_w, wall_energy_wh, gpu_power_w, gpu_util_pct, gpu_temp_c, gpu_clock_mhz, work_done, batt_status, batt_charge_mw, batt_discharge_mw, gpu_energy_mj` (battery columns and NVML's GPU energy counter since December 2026; blank where they cannot be read) |
| `<task>_plan.csv` | `order, label, clock, repeat, status, run_id` |
| `runs.csv` | `run_id, device, label, mode, cpu_load, start_utc, end_utc, duration_s, work_done, idle_w, wall_energy_wh, above_idle_wh, gpu_energy_wh, avg_clock_mhz, max_temp_c, log_file` |

Timestamps in UTC; power in W; energy in Wh; clock in MHz.

## Checklist (print or keep open during a sweep)

- [ ] Mains power, battery not charging
- [ ] Power plan noted; brightness fixed; adaptive brightness off; screen-off and sleep = Never
- [ ] Browser closed; sync and updates paused
- [ ] Plug answers at its IP
- [ ] llama-server running (LLM jobs)
- [ ] Administrator PowerShell in `scripts/`; correct branch
- [ ] New plan file name
- [ ] Start time and room noted
- [ ] Control run passed (±5%)
- [ ] Hands off until the sweep ends; disturbances written down
- [ ] Files moved, rows appended, plan checked, analysis and output check run
