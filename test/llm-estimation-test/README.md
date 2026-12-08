# LLM Estimation Test

Can an LLM predict how long a GPU job will take and how much energy it will use, before the job runs? This folder tests that question against wall-power measurements.

> **Relation to `test/shelly-plug-test`:** the measurement method is the same (Shelly plug + NVML + clock lock), but it was run independently on a **second laptop (RTX 3060)**. The new parts here are the LLM estimation test, the observer-effect finding, and per-second battery logging.

## Hardware and setup

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB, driver 610.88 |
| Operating system | Windows 11 |
| Wall meter | Shelly Plug M Gen3, read once per second over its local HTTP API |
| GPU telemetry | NVML, once per second (power, energy counter, clock, temperature) |
| Battery | Windows WMI, once per second; charge limit 80% |
| GPU setting | Clock lock with `nvidia-smi -lgc` (`-pl` is not supported on this GPU) |
| Job | Fixed number of 4096×4096 fp16 matrix multiplications (PyTorch, CUDA) |
| LLM (predictor) | Gemini 3.5 Flash Lite, via Google's cloud API (free tier); not run locally |

## Measurement rules

The first idle readings were about 70 W; the real idle power was about 28 W. Three effects were found and removed:

| Effect | Size | Fix |
|---|---|---|
| Battery was charging | +40 W | Charge limit 80%; every sample logs `bat_charging`, must be 0 |
| **Observer effect:** polling NVML wakes the sleeping GPU | +32 W (27.9 → 59.6 W, A/B test) | Idle is measured with `--no-gpu` |
| System went to Modern Standby | logging froze for 18 min | Recorder blocks sleep while running |

Idle is measured again in every session: 28.1 W on 18 Nov, 15.1 W on 22 Nov, 25–29 W in 8 valid runs on 5 Dec. The 22 Nov value could not be reproduced (see *Idle difference* below).

**Net energy** = wall energy during the job − idle power × duration.

## Test 1: GPU clock → duration and energy (18 Nov)

20,000 multiplications, one run per setting:

| GPU clock | Duration | Wall power | GPU power | Net energy |
|---|---|---|---|---|
| default (~1660 MHz) | 115 s | 127 W | 84 W | 3.16 Wh |
| 1200 MHz | 160 s | 97 W | 50 W | **3.07 Wh** |
| 900 MHz | 213 s | 87 W | 40 W | 3.46 Wh |

- Duration scales with 1/clock: `duration ≈ 115.3 s × (work / 20000) × (1660 / MHz)`.
- Net energy is lowest near 1200 MHz; at 900 MHz the job runs so long that energy rises again. This matches the matrix-job result in `shelly-plug-test`.

## Test 2: LLM prediction vs measurement

**Method**

1. **19 Nov:** the LLM was asked to predict duration, wall power and net energy for two jobs that had **not been measured**. It was not asked to run them. Each question was asked 3 times at 3 information levels:
   - **A**: job description and GPU name only
   - **B**: + hardware facts, idle power, energy definitions
   - **C**: + the Test 1 measurements
2. **22 Nov:** both jobs were run and measured.
3. Predictions were compared with the measurements. The formula from Test 1 (no LLM) was added as a baseline.

**Measured**

| Job | Duration | Wall power | Net energy |
|---|---|---|---|
| 30,000 mult. @ 1500 MHz | 191.7 s | 116.8 W | 5.41 Wh |
| 10,000 mult. @ default | 57.3 s | 126.5 W | 1.77 Wh |

**Mean absolute error of the duration prediction**

| Method | 30,000 @ 1500 MHz | 10,000 @ default |
|---|---|---|
| Formula (no LLM) | **0.2%** | **0.6%** |
| LLM, level A | 76% | 75% |
| LLM, level B | 31% | 23% |
| LLM, level C | 17.5% | 0.6% |

**Observations**

- Without information, the LLM predicts the job about 4× too fast.
- More information helps (A → B → C), but the LLM struggles with a setting it has not seen (1500 MHz).
- In 1 of 6 level-B answers, the energy was miscalculated by a factor of 10.
- A simple formula fitted to measurements beats every LLM level.
- **Proposal:** let the LLM turn the job description into parameters, and let a measurement-based formula compute duration and energy.

### Prompt (English translation)

The prompt is built from blocks; level A uses blocks 3–4, level B adds block 1, level C adds blocks 1 and 2.

1. **Guideline (B, C):** Hardware and measurement context: laptop, NVIDIA GeForce RTX 3060 Laptop GPU (6 GB), Windows 11. GPU power limit: 70 W by default, up to ~85 W with Dynamic Boost. GPU core clock under load in default mode is about 1650 MHz; with a clock lock (e.g. 1200 MHz) the GPU runs at that fixed frequency, the VRAM clock does not change. Measurement: the laptop's wall power (plug meter); idle wall power is 28.1 W. Net energy = wall energy during the job − 28.1 W × duration. Physical frame: energy = power × time; for compute-bound jobs duration is roughly inversely proportional to frequency; power rises with frequency and voltage.
2. **Measured examples (C):** "Measured results of the same kind of job on this machine:" followed by the three Test 1 runs (iterations, clock, duration, mean wall power, net energy).
3. **Job:** "GPU: NVIDIA GeForce RTX 3060 Laptop GPU (laptop). Job: *N* 4096×4096 fp16 matrix multiplications with PyTorch (torch.matmul, CUDA). Setting: GPU core clock locked to *X* MHz (nvidia-smi -lgc)" or "default GPU clock (no lock)".
4. **Instruction:** "Do NOT run this job. Only predict how long it would take on this GPU, the mean wall power and the net energy. If information is missing, make reasonable assumptions and state them in the reasoning."

## Test 3: LLM prefill vs decode per GPU clock (5 Dec)

An LLM job has two phases: **prefill** (reading the input; parallel, compute-bound) and **decode** (writing the output one token at a time; memory-bound). They were measured separately with `llama-bench` (llama.cpp build 12774, Qwen3.5-4B Q4_K_M, all layers on the GPU):

- prefill job: 1024 input tokens × 60 repetitions (61,440 tokens)
- decode job: 256 output tokens × 5 repetitions (1,280 tokens)
- 4 GPU settings (full, 1500, 1200, 900 MHz), 3 rounds per setting, prefill/decode order shuffled in every round
- idle reference: 27.9 W, taken right before the blocks

Mean of 3 jobs, change against full speed (`results/llm_token_profile.csv`):

| Clock | Prefill tokens/s | Slowdown | Wall energy | GPU energy | Decode tokens/s | Slowdown | Wall energy | GPU energy |
|---|---|---|---|---|---|---|---|---|
| full (~1390–1490 MHz) | 2804 | – | – | – | 72.9 | – | – | – |
| 1500 MHz | 2777 | +0.8% | +0.7% | −1.1% | 73.1 | −0.3% | −1.1% | −3.5% |
| 1200 MHz | 2364 | +18.5% | +16.1% | −10.9% | 69.6 | +4.8% | +1.4% | −8.8% |
| 900 MHz | 1844 | +51.8% | +30.7% | −3.3% | 57.2 | +27.6% | +9.1% | −4.7% |

Wall and GPU energy are per token. Tokens/s comes from `llama-bench` and excludes model loading; energy uses the whole job window, which includes ~3 s of loading at every clock. The spread between the 3 repetitions is 0.5–4.6% for wall energy.

**Observations**

- **Decode slows down much less than prefill** (1200 MHz: +4.8% vs +18.5%), as expected for a memory-bound phase (H3). Output-heavy jobs are therefore cheaper to slow down.
- **Full speed ≈ 1500 MHz.** At full speed the GPU is already at its power cap (throttle reason `0x4`) and runs at 1390–1490 MHz, so a 1500 MHz lock changes nothing.
- **GPU energy falls, wall energy rises** at 1200 and 900 MHz (H4). On this laptop a lower clock never saved wall energy for the LLM job, unlike the RTX 4060 laptop in `shelly-plug-test` (−25% at 1200 MHz).
- **The rest of the system draws more when the clock is locked:** wall − GPU power is 39 W at full speed and 55–58 W at 1200/900 MHz during prefill. A possible cause is the laptop moving its shared power budget from the GPU to the CPU (Dynamic Boost); this is not verified.
- **Clocks 1800 and 2100 MHz were not measured.** `shelly-plug-test` sweeps 900–2100 MHz, but this GPU already runs at 1390–1490 MHz at full speed (power cap), so locks above that give the same result as `full` (1500 MHz already matches it within 1%).
- **Protocol format:** `scripts/export_protocol_format.py` writes the same jobs as `results/protocol_format/runs.csv` and one `run_<run_id>.csv` per job, with the columns of `shelly-plug-test` (device `pc-2`). These runs had no control run and no cool-down; `idle_w` is the separate idle run with NVML off.
- **Token model input** (full speed): 0.357 s per 1000 input tokens and 13.7 s per 1000 output tokens, so one output token costs about 38 input tokens of time.

## Idle difference (issue #11, 5 Dec)

Idle was 28.1 W on 18 Nov and 15.1 W on 22 Nov. To find the cause, idle was measured on 5 Dec with one setting changed at a time (200 s each, first 20 s dropped, NVML off, battery not charging; script order: baseline, settings, baseline again):

| Setting changed | Idle (mean) |
|---|---|
| none (baseline, start) | 29.0 W |
| brightness 30% (22 Nov value) | 28.7 W |
| brightness 0% | 26.9 W |
| display off | 27.9 W |
| power plan Balanced | 24.7 W |
| refresh rate 60 Hz | 26.7 W |
| none (baseline, end) | 26.8 W |
| NVIDIA GPU disabled in Device Manager (not valid as idle) | 40.6 W |

- No single display or power setting explains a 13 W drop; each changes idle by 3 W or less, and the two baselines differ by 2.2 W.
- Disabling the NVIDIA GPU **raised** idle by about 13 W: without its driver the GPU is not put into its low-power state. In normal idle Windows reports the GPU in D3 (sleep). The GPU power state can therefore move idle by about the size of the gap, but this test cannot show what was different on 22 Nov.
- **Conclusion:** the 15.1 W of 22 Nov was not reproduced in 9 valid idle runs on two other days (25–29 W). It is treated as a one-off. Idle is measured in every session, and gross energy, which does not depend on idle, is used when comparing days.

## Test 4: real LLM tasks per GPU clock, same protocol as pc-1 (7 Dec)

The classification (480 complaints) and synthetic-data (32 complaints) tasks of `test/shelly-plug-test`, with the same task files, the same `run_tasks.py` and the same llama-server settings (temperature 0, seed 42, thinking off, `-c 4096 --parallel 1`), on this laptop with Qwen3.5-4B Q4_K_M. `scripts/task_sweep.py` follows `MEASUREMENT_PROTOCOL.md`: control run (±5%), warm-up, cool below 50 °C, 30 s idle before and after, 3 repeats per clock in shuffled order (seed 42), plan file. Both control runs passed (+0.8%, +2.2% against this laptop's reference of 2.006 Wh). The results are computed with the analysis functions of `shelly-plug-test/scripts/analyze_sweep.py` (imported, not copied), so both laptops use the same formulas.

Wall energy / duration relative to full speed, means of 3 runs:

| GPU clock | Classification pc-2 | Classification pc-1 | Synthetic data pc-2 | Synthetic data pc-1 |
|---|---|---|---|---|
| 900 MHz | +10% / +31% | +5% / +68% | +3% / +25% | −6% / +37% |
| 1200 MHz | +2% / +10% | −10% / +37% | −4% / +4% | −20% / +11% |
| 1500 MHz | +2% / +1% | −15% / +20% | −1% / −1% | −19% / +5% |
| full speed (duration) | 127 s (1514 MHz) | 184 s (2404 MHz) | 99 s (1328 MHz) | 203 s (2212 MHz) |
| tokens per job (input / output) | 129,967 / 2,579 | 129,967 / 2,661 | 2,506 / 6,509 | 2,506 / 8,416 |

![pc-1 vs pc-2](results/task_sweeps/compare_pc1_pc2.png)

Prefill (input) and decode (output) speed from the per-request times of `run_tasks.py`:

| GPU clock | Classification prefill | decode | Synthetic data prefill | decode |
|---|---|---|---|---|
| 900 MHz | 1160 t/s (+39%) | 64 t/s (+26%) | 579 t/s (+28%) | 56 t/s (+27%) |
| 1200 MHz | 1414 t/s (+14%) | 77 t/s (+5%) | 657 t/s (+13%) | 68 t/s (+4%) |
| 1500 MHz | 1572 t/s (+2%) | 81 t/s (+0%) | 730 t/s (+1%) | 71 t/s (−0%) |
| full | 1607 t/s | 81 t/s | 740 t/s | 71 t/s |

(% = longer prefill/decode time than at full speed.)

- **Lower clocks save no wall energy on this laptop.** The only saving is 1200 MHz for synthetic data (−4%, small but larger than the spread of the repeats, sd ≈ 0.03 Wh); for classification 1200 and 1500 MHz are within the spread of full speed (sd 0.17 Wh) and 900 MHz uses 10% more. On pc-1 the same tasks save 10–20% at 1200–1500 MHz. The reason is the full-speed clock: this GPU is power-limited to about 1330–1510 MHz at full speed, so 1500 MHz changes almost nothing and lower clocks only make the job longer while the rest of the laptop keeps drawing power. pc-1 runs at 2200–2400 MHz at full speed, where lowering the clock cuts much more GPU power.
- **GPU energy alone falls on both** (pc-2 classification −16%, synthetic data −7% at 1200 MHz), so a GPU-only meter would show savings that the wall meter does not. (These use pc-1's formula, power readings × time. NVML's energy counter gives 10% less GPU energy on this laptop and smaller savings: −13% and −6%. Duration and wall energy agree within 1% with this folder's own formulas.)
- **Input-heavy work slows down more (H3), on both laptops.** At 1200 MHz classification (2% output tokens) is +10% slower, synthetic data (72% output tokens) +4%. Inside the requests prefill slows by 13–14% and decode by 4–5%, close to Test 3 (+18.5% / +4.8%).
- At every clock all answers were identical to the first full-speed run (480/480 and 32/32, `results/task_sweeps/<task>_output_check.csv`).
- **Token model** (`results/task_sweeps/<task>_tokens.csv`): duration ≈ a · input + b · output + c · requests. At full speed a = 0.62 s per 1k input tokens (classification) and 1.35 s (synthetic data, short prompts are slower per token), b = 12.3–14.2 s per 1k output tokens, c = 0.03–0.09 s per request.
- **Idle:** `idle_w` follows pc-1's definition (idle1 phases of the sweep, 26.4 / 26.7 W). The separate idle run with NVML off was 34.5 W this time (taken right after setup, unsteady), so the observer effect of Test 3 did not show here: with llama-server running the GPU is not in its deep sleep state anyway. The `*_nvml_off` columns use that value; the % changes differ by at most 2 points.
- Summarization was not measured yet (about 3 more hours).

## Job profile (scheduler input)

The amount of work is given in the job's own unit (here: number of matrix multiplications), because duration and energy change with the GPU setting while the work does not. `results/job_profile.csv` lists duration and energy per job and GPU setting, with the same columns as `test/shelly-plug-test/results/job_profile.csv`, plus per-1000-unit columns for scaling to other job sizes.

Scaling check at default clock, per 1,000 multiplications:

| | 10,000 mult. (22 Nov) | 20,000 mult. (18 Nov) | Difference |
|---|---|---|---|
| Duration | 5.73 s | 5.77 s | 0.6% |
| Wall energy (gross) | 0.201 Wh | 0.203 Wh | 1% |
| Net energy (above idle) | 0.177 Wh | 0.158 Wh | 12% |

Duration and gross energy scale linearly with the amount of work, even across measurement days. Net energy does not, because idle power changed between the two days. For scheduling, gross energy may therefore be the more stable quantity.

## Limitations

- **One run per setting (matrix job).** `job_profile.csv` has `n_runs = 1` and no standard deviation, while `shelly-plug-test` measured every setting 3 times in shuffled order. The two profiles are therefore not equally reliable. The LLM test (Test 3) uses 3 shuffled repetitions.
- **Test 3 measures phases, not real requests.** Prefill and decode were run separately with fixed lengths and one model; a real request mixes both and adds per-request overhead (the `c` term of the token model).
- **Different job sizes per setting.** 1500 MHz was measured with 30,000 multiplications, the other clocks with 20,000. The per-1000 columns compensate for this (duration and gross energy scale linearly within 1%), but a direct comparison at equal size is stronger.
- **Idle varies by a few watts.** Two baselines with the same settings, 45 min apart, differed by 2.2 W. The 15.1 W of 22 Nov was never seen again; net energy of the 22 Nov runs (Test 2, `job_profile.csv`) is therefore less reliable than their duration and gross energy.
- One LLM and two test jobs.
- Clock locking is an indirect power limit, not a watt limit.

## Notes for combining with `shelly-plug-test`

- **Observer effect differs between laptops.** On this laptop (RTX 3060), polling NVML once per second woke the GPU and raised idle wall power by 32 W. On the `shelly-plug-test` laptop (RTX 4060) the GPU stays at about 1.75 W while polled, so that idle baseline is not affected. The effect depends on the machine and should be checked on every new one.
- **Idle definitions differ.** `shelly-plug-test` subtracts a fixed idle of 26.9 W; this folder subtracts the idle measured in the same session (`idle_w` column). If the scheduler reads both profiles, it needs one definition. Gross energy (`energy_wh`) is defined the same way in both and does not depend on idle.
- **Two recorders.** `shelly-plug-test/scripts/measure_run.py` and `scripts/recorder.py` do the same job. `recorder.py` adds per-second battery logging, `--no-gpu` for idle and sleep prevention; these could be merged into one tool.

## Structure

```
scripts/                          measurement, analysis and LLM scripts
data/reference_measurements.json  reference runs given to the LLM at level C
data/raw/                         one folder per recorder run, job log, LLM prediction logs, notes
results/                          summary tables computed from data/raw
```

## Scripts

| Script | Purpose |
|---|---|
| `recorder.py` | Logs wall power, GPU and battery every second; `--no-gpu` for idle |
| `matmul_job.py` | Runs a fixed number of matrix multiplications and logs start/end time |
| `analyze_job.py` | Computes duration and energy for one job from a recorder run |
| `build_summary.py` | Builds `results/measurement_summary.csv` from all runs; picks the same-day idle automatically |
| `llm_predict.py` | Asks the LLM for predictions (Gemini or Claude) and logs prompt + answer |
| `compare_predictions.py` | Compares predictions and the formula with measurements → `results/prediction_comparison.csv` |
| `job_profile.py` | Builds the job profile for the scheduler → `results/job_profile.csv` |
| `llama_job.py` | Runs one `llama-bench` job (prefill only or decode only) and logs start/end time and tokens/s |
| `llm_block.py` | One measurement block at one GPU setting: starts the recorder, runs shuffled prefill/decode rounds, stops the recorder |
| `llm_token_profile.py` | Per-clock prefill/decode profile → `results/llm_token_profile.csv` |
| `export_protocol_format.py` | Writes the LLM jobs in the `shelly-plug-test` file format → `results/protocol_format/` |
| `task_sweep.py` | Protocol clock sweep of one LLM task (control run, warm-up, cool-down, 30 s idle, shuffled repeats, plan file) |
| `task_analysis.py` | Task sweeps → `shelly-plug-test` file format, pc-1 analysis functions, tokens, answer check, pc-1 vs pc-2 → `results/task_sweeps/` |

Run all commands from this folder:

```bash
# idle, then a job (start the recorder, then the job ~10 s later)
python scripts/recorder.py --ip <PLUG_IP> --label idle_nogpu --no-gpu --duration 200
python scripts/recorder.py --ip <PLUG_IP> --label matmul_default --duration 180
python scripts/matmul_job.py --iters 20000 --tag default

# LLM predictions (needs GEMINI_API_KEY)
python scripts/llm_predict.py --model gemini-3.5-flash-lite --iters 30000 --mhz 1500 --repeats 3

# LLM prefill/decode block at one clock (set the clock first, see below)
python scripts/llm_block.py --clock 1200 --ip <PLUG_IP>

# rebuild the result tables
python scripts/build_summary.py
python scripts/compare_predictions.py
python scripts/job_profile.py
python scripts/llm_token_profile.py
python scripts/export_protocol_format.py
python scripts/task_analysis.py   # needs pandas, matplotlib
```

`llama_job.py` expects `llama-bench.exe` and the model in `C:\llama\` by default; other paths are given with `--bench` and `--model`. Model files (`*.gguf`) are not committed.

The clock lock (`nvidia-smi -lgc 1500,1500`, reset with `nvidia-smi -rgc`) needs an administrator PowerShell. Measurements and clock changes are started by a person, not by an agent (see `CONTRIBUTING.md`).

## Data notes

- Each run folder in `data/raw/` holds `samples.csv` (1 s samples), `events.jsonl` (errors, missed samples) and `meta.json` (settings and summary).
- `data/raw/notes.json` lists which runs are invalid and why. Invalid runs are kept but not used.
- **LLM prompts are in Turkish.** `llm_predictions.jsonl` stores the full prompt of every prediction exactly as sent, and the LLM's answer (also in Turkish). `llm_predict.py` keeps the prompt text and answer schema unchanged so repeat runs use the same experiment. The answer fields are `sure_s` (duration, s), `duvar_gucu_w` (wall power, W), `net_enerji_wh` (net energy, Wh) and `gerekce` (reasoning). An English translation is in *Prompt (English translation)* above.
- `data/raw/llama_raw/` holds the raw `llama-bench` JSON output of every LLM job (per-repetition timings, build, model).
- The `stop_file` paths in the 5 Dec `meta.json` files were shortened to the file name before committing (they contained the user folder name); `recorder.py` now logs only the file name.
- `llm_predictions_trial.jsonl` holds trial requests, including one with a faulty prompt (GPU name missing); these are not used in the results.
- The 18 and 22 Nov measurements were started by an AI coding agent on the user's request, before the rule in `CONTRIBUTING.md` existed. Later measurements are started by a person.
- **Cleanup before merging:** the machine name, plug address, plug MAC and GPU UUID were removed from run folder names, `meta.json` and `events.jsonl` (the repository is public), and Turkish free-text notes, one event message and the record keys of the LLM logs were translated to English. No measured value, prompt or LLM answer was changed; `samples.csv` files are byte-identical and all result tables were recomputed and checked to be identical. `recorder.py` no longer writes the removed fields.
