"""One measurement block at one GPU setting: recorder + prefill/decode jobs.

Starts the recorder, waits, then runs `--repeats` rounds of one prefill job
and one decode job (in shuffled order within each round), waits again and
stops the recorder. The GPU clock must already be set by the person running
the measurement (administrator PowerShell):

  nvidia-smi -lgc 1200,1200     (or nvidia-smi -rgc for full speed)

Example (run from test/llm-estimation-test):
  python scripts/llm_block.py --clock 1200 --ip <PLUG_IP>
"""

import argparse
import os
import random
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd):
  print(">", " ".join(cmd), flush=True)
  subprocess.run(cmd, check=True)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--clock", required=True, help="full, or the locked MHz")
  p.add_argument("--ip", required=True, help="Plug IP or hostname")
  p.add_argument("--repeats", type=int, default=3)
  p.add_argument("--pp-tokens", type=int, default=1024)
  p.add_argument("--pp-reps", type=int, default=60)
  p.add_argument("--tg-tokens", type=int, default=256)
  p.add_argument("--tg-reps", type=int, default=5)
  p.add_argument("--idle-s", type=int, default=15,
                 help="Idle seconds before and after the jobs")
  p.add_argument("--gap-s", type=int, default=10, help="Pause between jobs")
  p.add_argument("--seed", type=int, default=None)
  a = p.parse_args()

  rng = random.Random(a.seed)
  stop = os.path.join(tempfile.gettempdir(), f"llm_block_stop_{os.getpid()}")
  rec = subprocess.Popen([
      sys.executable, os.path.join(HERE, "recorder.py"), "--ip", a.ip,
      "--label", f"llm_{a.clock}", "--stop-file", stop,
      "--note", f"LLM prefill/decode block, clock {a.clock}; "
                f"{a.repeats} rounds of pp{a.pp_tokens}x{a.pp_reps} and "
                f"tg{a.tg_tokens}x{a.tg_reps}"],
      stdout=subprocess.DEVNULL)
  try:
    time.sleep(a.idle_s)
    for r in range(1, a.repeats + 1):
      jobs = [("prefill", a.pp_tokens, a.pp_reps, "pp"),
              ("decode", a.tg_tokens, a.tg_reps, "tg")]
      rng.shuffle(jobs)
      for kind, tokens, reps, short in jobs:
        run([sys.executable, os.path.join(HERE, "llama_job.py"),
             "--kind", kind, "--tokens", str(tokens), "--reps", str(reps),
             "--clock", a.clock, "--tag", f"llm_{a.clock}_{short}_r{r}"])
        time.sleep(a.gap_s)
    time.sleep(max(0, a.idle_s - a.gap_s))
  finally:
    open(stop, "w").close()
    rec.wait(timeout=30)
    os.remove(stop)
  print(f"Block {a.clock} done.")


if __name__ == "__main__":
  main()
