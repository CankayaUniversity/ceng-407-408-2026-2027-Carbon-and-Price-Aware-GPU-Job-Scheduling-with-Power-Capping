# Quick job benchmark

Estimates how long an LLM job will take **before it runs**, from a short benchmark of a few of its
requests, at the GPU setting in use and, with the job profiler's speed ratios, at every other
setting. Meant for a task that has no measured profile yet; for a measured task the job profiler
(`src/job_profiler`) is more accurate. A new model or computer needs its own profile for the other
settings.

## How it works

1. A random sample of the job's requests (default 20) is sent to llama-server with the same request
   settings as `run_tasks.py` (temperature 0, seed 42, same output limits, thinking off). One
   unmeasured request goes first, because the first request is slower. A reply with thinking
   (`<think>` or `reasoning_content`) stops the benchmark, as `run_tasks.py` counts it as failed.
2. For each sampled request the client measures the wall time; the server reports prompt and output
   tokens and its own prompt and output time.
3. The prompt token count of every request in the job is counted without inference
   (`/apply-template`, then `/tokenize`). The sample's true counts correct any constant difference.
4. `estimate.py` scales the sample to the whole job:
   * `tokens` (default): the prompt part with each request's own prompt tokens, the rest (writing the
     answer and the per-request overhead) with the sample's mean;
   * `mean`: every request takes the sample's mean wall time (used if the server cannot count tokens).

   The interval comes from the sample's spread (t distribution with a finite-population correction).

5. With `--setting` (the GPU setting in use during the benchmark), `transfer.py` carries the estimate
   to every setting of the job profiler's model: the prompt and output parts are multiplied by the
   GPU's speed ratios between the settings (from the profiler's fits of the measured tasks), the
   per-request overhead is kept. The interval then also includes the spread of these ratios between
   the measured tasks and the run-to-run variation of repeated runs (`results/job_profile.csv`),
   because the job will be a different run than the benchmark.

Every setting also gets the job's energy, because the scheduler computes cost and carbon from it:
the estimated duration times the profile tasks' mean wall power at that setting (`energy_wh`), and
the same with the power above idle (`above_idle_wh`), as in the job profiler's `predict()`. The
energy interval adds the spread of the power between the measured tasks to the duration's.

If the profile has no measurements of a task at a setting (e.g. a profile trained on incomplete
data), that task is left out of the ratios for that setting. A setting no task can carry the
benchmark to is reported as not available before any request is sent, and a setting whose ratios
rest on a single task is flagged, because its interval cannot include the spread of the ratios.

The sample's answers are not reused: the job still runs all requests afterwards, so the benchmark
is an extra cost. The output reports both `sample_s` (the measured requests only: about 4% of a
classification job, 17% of a summarization job) and `benchmark_elapsed_s` (the whole benchmark,
including the warm-up request and the token counting).

```powershell
python src/job_benchmark/run_benchmark.py --task summarize --input test/shelly-plug-test/data/tasks/summarize_test.jsonl --server-url http://127.0.0.1:8080 --setting full
```

Output: the estimate on screen and `src/job_benchmark/runs/benchmark_<task>_<time>.json` (numbers
only: request ids, token counts and times; no input or output text; not committed).

## How accurate is it?

`evaluate_sampling.py` replays the 54 measured LLM task runs (3 tasks × 6 GPU settings × 3 repeats,
`test/shelly-plug-test/data/raw/requests/`): for every run it draws k random requests 300 times,
estimates the run's wall time from them alone and compares it with the measured wall time.

```powershell
python src/job_benchmark/evaluate_sampling.py
```

Results (`results/sampling_accuracy.csv`, `tokens` method; error in % of the measured job duration):

|Task (requests per job)|k|Median error|90th percentile error|90% interval coverage|
|-|-:|-:|-:|-:|
|classify (480)|10|3.5%|8.4%|90%|
|classify (480)|20|2.5%|6.3%|89%|
|classify (480)|40|1.8%|4.3%|90%|
|summarize (120)|10|2.4%|5.7%|90%|
|summarize (120)|20|1.7%|4.0%|90%|
|summarize (120)|40|1.1%|2.5%|90%|
|synth (32)|10|0.8%|2.1%|90%|
|synth (32)|20|0.5%|1.1%|90%|

The `mean` method is slightly worse for classify and summarize and the same for synth. The intervals
cover the measured duration about as often as stated. For comparison, the job profiler's
leave-one-repeat-out run error is 1.1% (classify), 0.3% (summarize) and 0.7% (synth) on average over
the six settings, using every earlier measurement of the task (optimistic, because the same documents
appear in the other repeats).

### Other GPU settings

`evaluate_transfer.py` treats each task in turn as new: the speed ratios and the run-to-run variation
come from the other two tasks only, a sample of 20 requests is drawn from the new task's run at one
setting (100 times), and the estimates for the five other settings are compared with the measured
runs (same repeat number) at those settings.

```powershell
python src/job_benchmark/evaluate_transfer.py
```

The methods are compared on the same estimates: if one method cannot make an estimate (e.g. no
other task has measurements at that setting), it is left out for every method and counted in the
`unavailable` column; runs that are missing or incomplete are listed, as they give no sample or target.
A task with no estimate that every method could make stays in the table with 0 comparisons.

Results (`results/transfer_accuracy.csv`; median error in % of the measured job duration, all
benchmark and target setting pairs):

|New task|Benchmark + speed ratios|Same duration at every setting|Other tasks' profile only|90% interval coverage|
|-|-:|-:|-:|-:|
|classify|2.9%|20.0%|9.7%|89%|
|summarize|1.8%|11.2%|1.9%|91%|
|synth|0.8%|8.3%|1.3%|84%|

Energy (the same estimates times the other tasks' mean wall power, against the wall energy the plug
measured for each run):

|New task|Benchmark + speed ratios|Same duration at every setting|Other tasks' profile only|90% interval coverage|
|-|-:|-:|-:|-:|
|classify|3.9%|19.6%|6.5%|85%|
|summarize|2.5%|10.2%|2.7%|95%|
|synth|3.7%|9.4%|3.1%|71%|

The energy error is larger than the duration error because tasks draw different power at the same
setting: up to about 5% above or below the other tasks' mean here (their idle power also differs,
21–26 W, so conditions probably changed between the measurement days). The intervals
include this spread as estimated from the other tasks, which is too little for synth, whose power
differs from the other two more than they differ from each other. Measuring the job's own power
during the benchmark (plug or NVML) would address this; it is not done yet.

The setting changes a job's duration by up to 1.7 times (classify, 900 MHz vs full), so the
benchmark alone is not enough; the other tasks' profile alone is biased for a task unlike them (classify: short answers,
different overhead). The speed ratios are a property of the GPU, the job's own level comes from the
sample. The output part uses the ratio of the per-token slopes: with the fitted intercepts, the
ratios were wrong for answers much shorter than the measured tasks' (classify median error 7.2%).

Limits of the replay:
* The logs have no per-request wall time, so each sampled request gets its run's mean overhead
  (time outside the server's own timings: about 60–75 ms for classify and summarize, 10–20 ms for
  synth); in a real benchmark this overhead varies per request, so real errors are somewhat larger.
* Synth jobs have only 32 requests, so a sample of 20 is most of the job; its small error is not
  comparable with the other tasks.
* One computer (pc-1), one model, sequential requests; batching changes per-request times.
* Only three tasks: each "new" task is predicted from two others, and a new model or computer needs
  its own profile for the speed ratios.

## Tests

```powershell
cd src/job_benchmark; python -m pytest -q
```

With the coverage policy used in CI (from the repository root):

```powershell
python .github/scripts/run_component_tests.py job-benchmark
```

Unit tests of the estimator and the speed ratios, a replay on a small synthetic log, a short
leave-one-task-out replay on the measured runs, and the command against a fake llama-server (no GPU
needed).
