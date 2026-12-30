"""Run one copy of a script on each GPU and wait for them."""
import os
import subprocess
import sys
import time


def run_on_all(script, args, count, logs, progress, every=60):
    """Start `count` copies with --shard k --of count. Raises with the last log lines if one fails."""
    logs.mkdir(parents=True, exist_ok=True)
    files = [logs / f"{script.removesuffix('.py')}_{k}.log" for k in range(count)]
    jobs = []
    for k, file in enumerate(files):
        jobs.append(subprocess.Popen([sys.executable, script, *args, "--shard", str(k), "--of", str(count)],
                                     env={**os.environ, "CUDA_VISIBLE_DEVICES": str(k)},
                                     stdout=open(file, "w"), stderr=subprocess.STDOUT))
    try:
        while any(job.poll() is None for job in jobs):
            print(time.strftime("%H:%M"), progress(), flush=True)
            time.sleep(every)
    except KeyboardInterrupt:
        for job in jobs:                       # Stop in the notebook also stops the readers
            job.terminate()
        raise
    for job, file in zip(jobs, files):
        if job.returncode != 0:
            print(f"--- last lines of {file.name}", *file.read_text().splitlines()[-20:], sep="\n")
            raise RuntimeError(f"{script} failed. Run the cell again to continue, or send me the lines above.")
    print(time.strftime("%H:%M"), progress(), "finished")
