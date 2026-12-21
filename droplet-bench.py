#!/usr/bin/env python3
"""Many-core benchmark run for a short-lived cloud box (tmp branch only).

Finds where adding parallel workers stops paying off, to pick a new
Scheduler::AUTO_PROCESSES_LIMIT, and collects what the 16c/32t dev box cannot show:
scaling past 32 threads, memory at high widths, SMT yield and NUMA on a server part,
and whether the main process or the scheduler becomes the bottleneck.

Workload: PHPStan's self-analysis (build/phpstan.neon, ~3,250 files). Every cell is a
"cold" run like perf/compare.sh measures: result cache cleared, container cache warm,
through the restart, the user's real path. All full runs share one tmpDir, so each is
scheduled by the per-file analysis times the run before it recorded (which
clear-result-cache keeps), like a user who ran PHPStan before; the notimes phase covers
a first run. Workers are pinned with an explicit
maximumNumberOfProcesses, which bypasses the auto cap (and pool size is still bounded by
nproc and by floor(files / jobSize / minimumNumberOfJobsPerProcess)).

Phases, in priority order (later ones can be cut if time runs out):
  env      hardware/software inventory, diagnose output
  build    builds the turbo extension (PGO by default) and checks it is active
  smoke    one quick 2-width run on a small subset, aborts early if something is broken
  warmup   one full run at full width (discarded)
  sweep    fork + turbo, every width 1..nproc       -> the scaling curve and the knee
  spawn    spawn without turbo (phar-without-turbo / Windows / no-pcntl persona) -> memory without COW
  smt      W = physical cores on one thread per core vs both threads of half the cores
  jobsize  jobSize 10 vs the default 20 at high widths (the guided scheduler's round trips)
  numa     one node vs spread over nodes (only when the box has more than one node)
  notimes  the scheduler without recorded analysis times (a first run, or CI without the cache)
  summary  summary.md with the tables and a suggested knee; then a tarball

Every cell is appended to results.csv as soon as it finishes. Re-running with the same
--out skips the cells already there, so an interrupted run resumes where it stopped.

Usage (run inside tmux, so a dropped SSH session doesn't kill it):
  ./droplet-bench.py                 # everything, results in bench-results/<host>-<date>
  ./droplet-bench.py --plan          # list the cells and a rough time estimate, run nothing
  ./droplet-bench.py --phases sweep --widths 1,16,32 --reps 3   # e.g. the dev-box calibration
  ./droplet-bench.py --phases summary --out bench-results/...   # re-summarize

Needs: php (cli, dev headers for the turbo build), pcntl + posix, a C++ compiler, make,
python3. Optional: perf (linux-tools) for instructions/cycles, so CPU growth can be split
into duplicated work (instructions) and contention (IPC).
"""

import argparse
import csv
import datetime
import glob
import json
import math
import os
import re
import resource
import shutil
import socket
import statistics
import subprocess
import sys
import tarfile
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
BASE_CONFIG = os.path.join(ROOT, 'build', 'phpstan.neon')
TURBO_SO = os.path.join(ROOT, 'turbo-ext', 'phpstan_turbo.so')
SMOKE_PATHS = ['src/Parallel', 'src/Process']
SAMPLE_INTERVAL = 0.1
CLK_TCK = os.sysconf('SC_CLK_TCK')
# a php child of the main process that used less CPU than this is not a worker
WORKER_MIN_CPU_TICKS = max(1, CLK_TCK // 20)
ALL_PHASES = ['env', 'build', 'smoke', 'warmup', 'sweep', 'spawn', 'smt', 'jobsize', 'numa', 'notimes', 'summary']

FIELDS = [
    'key', 'phase', 'label', 'mode', 'turbo', 'job_size', 'width', 'rep', 'cpus', 'config', 'times',
    'status', 'exit', 'wall_s', 'user_s', 'sys_s', 'cpu_s',
    'workers_seen', 'workers_reported', 'mechanism',
    'tree_pss_mb', 'main_peak_mb', 'worker_peak_mb', 'memavail_drop_mb',
    't_first_worker_s', 't_first_exit_s', 't_last_exit_s', 'tail_s', 'finalize_s',
    'main_cpu_s', 'main_util', 'avg_busy_cores', 'max_running',
    'errors', 'steal_pct', 'load1_before',
    'instructions', 'cycles', 'ipc', 'context_switches', 'cpu_migrations',
    'started_at',
]


def log(msg):
    print(f'[{datetime.datetime.now():%H:%M:%S}] {msg}', flush=True)


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, **kw)


# ---------------------------------------------------------------- topology

def read_int_list(spec):
    out = []
    for part in spec.strip().split(','):
        if not part:
            continue
        if '-' in part:
            a, b = part.split('-')
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def topology():
    cpus = sorted(os.sched_getaffinity(0))
    cores = {}
    for cpu in cpus:
        try:
            with open(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list') as f:
                siblings = tuple(read_int_list(f.read()))
        except OSError:
            siblings = (cpu,)
        cores.setdefault(siblings, []).append(cpu)
    core_list = sorted((sorted(v) for v in cores.values()), key=lambda c: c[0])
    nodes = {}
    for path in glob.glob('/sys/devices/system/node/node[0-9]*/cpulist'):
        node = int(re.search(r'node(\d+)', path).group(1))
        with open(path) as f:
            node_cpus = [c for c in read_int_list(f.read()) if c in cpus]
        if node_cpus:
            nodes[node] = node_cpus
    return {
        'cpus': cpus,
        'nproc': len(cpus),
        'cores': core_list,
        'physical': len(core_list),
        'threads_per_core': max(len(c) for c in core_list),
        'nodes': nodes,
    }


# ---------------------------------------------------------------- planning

class Cell:
    def __init__(self, phase, label, width, rep, *, mode='fork', turbo=True, job_size=20,
                 cpus=None, config=BASE_CONFIG, paths=None):
        self.phase = phase
        self.label = label
        self.width = width
        self.rep = rep
        self.mode = mode
        self.turbo = turbo
        self.job_size = job_size
        self.cpus = cpus
        self.config = config
        self.paths = paths or []

    @property
    def key(self):
        return f'{self.phase}|{self.label}|{self.mode}|t{int(self.turbo)}|j{self.job_size}|w{self.width}|r{self.rep}'


def sweep_widths(nproc, physical):
    if nproc <= 64:
        widths = set(range(8, nproc + 1, 4))
    else:
        widths = set(range(8, 33, 4)) | set(range(40, nproc + 1, 8))
    widths |= {1, 2, 4, physical, nproc}
    return sorted(w for w in widths if 1 <= w <= nproc)


def interleaved(widths, reps, single_below, make):
    """rep 0 ascending, rep 1 descending, ... so slow drift doesn't line up with width.
    Widths up to single_below run once: they are long and deterministic enough."""
    cells = []
    for rep in range(reps):
        order = widths if rep % 2 == 0 else list(reversed(widths))
        for w in order:
            if w <= single_below and rep > 0:
                continue
            cells.append(make(w, rep))
    return cells


def plan(args, topo):
    nproc, physical = topo['nproc'], topo['physical']
    widths = [int(w) for w in args.widths.split(',')] if args.widths else sweep_widths(nproc, physical)
    widths = [w for w in widths if w <= nproc]
    phases = {}

    # jobSize 2 so the small subset still makes enough jobs for a real worker pool
    phases['smoke'] = [
        Cell('smoke', 'smoke', 1, 0, job_size=2, paths=SMOKE_PATHS),
        Cell('smoke', 'smoke', min(4, nproc), 0, job_size=2, paths=SMOKE_PATHS),
        Cell('smoke', 'smoke-spawn', min(4, nproc), 0, mode='spawn', turbo=False, job_size=2, paths=SMOKE_PATHS),
    ]
    phases['warmup'] = [Cell('warmup', 'warmup', nproc, 0)]
    phases['sweep'] = interleaved(widths, args.reps, args.single_below,
                                  lambda w, r: Cell('sweep', 'fork-turbo', w, r))

    spawn_widths = sorted({w for w in (8, 16, 20, 32, physical, nproc) if w <= nproc})
    if args.widths:
        spawn_widths = [w for w in widths if w >= 2]
    phases['spawn'] = interleaved(spawn_widths, max(1, args.reps - 1), 0,
                                  lambda w, r: Cell('spawn', 'spawn-noturbo', w, r, mode='spawn', turbo=False))

    smt = []
    if topo['threads_per_core'] >= 2 and physical >= 2:
        spread = [c[0] for c in topo['cores']]
        packed = [cpu for core in topo['cores'] for cpu in core][:physical]
        for r in range(args.reps):
            smt.append(Cell('smt', 'one-thread-per-core', physical, r, cpus=spread))
            smt.append(Cell('smt', 'both-threads-half-cores', physical, r, cpus=packed))
    phases['smt'] = smt

    job_widths = sorted({w for w in (32, nproc) if w <= nproc and w >= 8})
    phases['jobsize'] = interleaved(job_widths, args.reps, 0,
                                    lambda w, r: Cell('jobsize', 'job10', w, r, job_size=10))

    numa = []
    if len(topo['nodes']) > 1:
        node_cpus = list(topo['nodes'].values())
        k = len(node_cpus[0])
        spread = []
        i = 0
        while len(spread) < k:
            for nc in node_cpus:
                if i < len(nc) and len(spread) < k:
                    spread.append(nc[i])
            i += 1
        for r in range(max(1, args.reps - 1)):
            numa.append(Cell('numa', 'one-node', k, r, cpus=node_cpus[0]))
            numa.append(Cell('numa', 'spread-nodes', k, r, cpus=spread))
    phases['numa'] = numa

    notimes_widths = sorted({w for w in (16, 32, nproc) if 2 <= w <= nproc})
    if args.widths:
        notimes_widths = [w for w in widths if w >= 2]
    phases['notimes'] = interleaved(notimes_widths, max(1, args.reps - 1), 0,
                                    lambda w, r: Cell('notimes', 'fork-turbo-no-times', w, r))
    return phases


def estimate_seconds(cell, wall1):
    """Very rough: wall(W) ~ wall1 / effective parallelism, plus fixed boot/finalize."""
    if cell.phase == 'smoke':
        return 20
    w = cell.width
    eff = w if w <= 8 else 8 + (w - 8) * 0.55
    base = wall1 * (1.3 if not cell.turbo else 1.0)
    return 4 + base / eff


# ---------------------------------------------------------------- running a cell

def proc_snapshot():
    snap = {}
    for pid in os.listdir('/proc'):
        if not pid.isdigit():
            continue
        try:
            with open(f'/proc/{pid}/stat') as f:
                data = f.read()
        except OSError:
            continue
        lp, rp = data.find('('), data.rfind(')')
        comm = data[lp + 1:rp]
        rest = data[rp + 2:].split()
        snap[int(pid)] = (int(rest[1]), rest[0], int(rest[11]) + int(rest[12]), comm)
    return snap


def descendants(snap, root):
    children = {}
    for pid, (ppid, _, _, _) in snap.items():
        children.setdefault(ppid, []).append(pid)
    out, stack = [], [root]
    while stack:
        p = stack.pop()
        for c in children.get(p, []):
            out.append(c)
            stack.append(c)
    return out


def meminfo_available_kb():
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1])
    return 0


def cpu_stat():
    with open('/proc/stat') as f:
        vals = [int(v) for v in f.readline().split()[1:]]
    total = sum(vals[:8])
    steal = vals[7] if len(vals) > 7 else 0
    return total, steal


def to_mb(value, unit):
    factor = {'B': 1 / 1048576, 'kB': 1 / 1024, 'MB': 1, 'GB': 1024, 'TB': 1048576}[unit]
    return round(float(value) * factor, 1)


def parse_phpstan_output(stderr):
    res = {}
    m = re.search(r'Total peak memory: ([\d.]+) (\w+)', stderr)
    if m:
        res['tree_pss_mb'] = to_mb(*m.groups())
    m = re.search(r'Peak memory: ([\d.]+) (\w+) \(main process\), ([\d.]+) (\w+) \((?:the (\w+) worker|largest of (\d+) (\w+) workers)\)', stderr)
    if m:
        res['main_peak_mb'] = to_mb(m.group(1), m.group(2))
        res['worker_peak_mb'] = to_mb(m.group(3), m.group(4))
        res['workers_reported'] = int(m.group(6)) if m.group(6) else 1
        res['mechanism'] = m.group(7) or m.group(5)
    else:
        m = re.search(r'^Peak memory: ([\d.]+) (\w+)\s*$', stderr, re.M)
        if m:
            res['main_peak_mb'] = to_mb(*m.groups())
            res['workers_reported'] = 0
            res['mechanism'] = 'in-process'
    return res


def parse_perf(path):
    res = {}
    if not os.path.exists(path):
        return res
    with open(path) as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 3 or parts[0].startswith('<') or not parts[0]:
                continue
            try:
                value = float(parts[0])
            except ValueError:
                continue
            event = parts[2]
            if event.startswith('instructions'):
                res['instructions'] = int(value)
            elif event.startswith('cycles'):
                res['cycles'] = int(value)
            elif event.startswith('context-switches') or event.startswith('cs'):
                res['context_switches'] = int(value)
            elif event.startswith('cpu-migrations'):
                res['cpu_migrations'] = int(value)
    if res.get('instructions') and res.get('cycles'):
        res['ipc'] = round(res['instructions'] / res['cycles'], 3)
    return res


def analyse_timeline(ticks, root_pid, wall):
    """ticks: list of (t, snapshot-of-descendants). Finds the analysing main process (the
    php process with the most busy php children) and its workers, then derives the phases.
    Children that never do real work are not workers - the restart's composed-ini watchdog
    (RestartManager::startComposedIniWatchdog) is a php child of the main process too."""
    max_cpu = {}
    for _, snap in ticks:
        for pid, (_, _, cpu, _) in snap.items():
            max_cpu[pid] = max(max_cpu.get(pid, 0), cpu)
    busy = {pid for pid, cpu in max_cpu.items() if cpu >= WORKER_MIN_CPU_TICKS}

    php_children_max = {}
    for _, snap in ticks:
        php_parent = {}
        for pid, (ppid, _, _, comm) in snap.items():
            if not comm.startswith('php') or pid not in busy:
                continue
            p = ppid
            while p in snap and not snap[p][3].startswith('php'):
                p = snap[p][0]
            if p in snap:
                php_parent[pid] = p
        counts = {}
        for pid, p in php_parent.items():
            counts[p] = counts.get(p, 0) + 1
        for p, n in counts.items():
            php_children_max[p] = max(php_children_max.get(p, 0), n)

    candidates = [p for p, n in php_children_max.items() if n >= 1]
    main = max(candidates, key=lambda p: php_children_max[p]) if candidates else None
    if main is None:
        # serial: the deepest php process does the work
        depth = {}
        for _, snap in ticks:
            for pid, (ppid, _, _, comm) in snap.items():
                if comm.startswith('php'):
                    d, p = 0, pid
                    while p in snap:
                        d, p = d + 1, snap[p][0]
                    depth[pid] = d
        main = max(depth, key=depth.get) if depth else None

    rows = []
    prev_cpu = {}
    prev_t = 0.0
    worker_alive_series = []
    for t, snap in ticks:
        dt = max(t - prev_t, 1e-6)
        workers = set()
        if main is not None:
            for pid, (ppid, _, _, comm) in snap.items():
                if not comm.startswith('php') or pid == main or pid not in busy:
                    continue
                p = ppid
                while p in snap and not snap[p][3].startswith('php'):
                    p = snap[p][0]
                if p == main:
                    workers.add(pid)
        tree_cpu = 0
        main_cpu = 0
        running = 0
        workers_running = 0
        for pid, (_, state, cpu, _) in snap.items():
            delta = cpu - prev_cpu.get(pid, 0)
            prev_cpu[pid] = cpu
            tree_cpu += delta
            if pid == main:
                main_cpu += delta
            if state == 'R':
                running += 1
                if pid in workers:
                    workers_running += 1
        rows.append({
            't': round(t, 2),
            'workers_alive': len(workers),
            'workers_running': workers_running,
            'running': running,
            'busy_cores': round(tree_cpu / CLK_TCK / dt, 2),
            'main_util': round(main_cpu / CLK_TCK / dt, 2),
            'main_cpu_s': main_cpu / CLK_TCK,
        })
        worker_alive_series.append((t, len(workers)))
        prev_t = t

    res = {'max_running': max((r['running'] for r in rows), default=0)}
    alive = [(t, n) for t, n in worker_alive_series if n > 0]
    if alive:
        peak = max(n for _, n in alive)
        res['workers_seen'] = peak
        t_first = alive[0][0]
        t_last = alive[-1][0]
        t_peak_first = next(t for t, n in alive if n == peak)
        # no sampled tick with a partly drained pool = all workers ended within one tick
        t_first_exit = next((t for t, n in alive if t > t_peak_first and n < peak), t_last)
        res.update({
            't_first_worker_s': round(t_first, 2),
            't_first_exit_s': round(t_first_exit, 2),
            't_last_exit_s': round(t_last, 2),
            'tail_s': round(t_last - t_first_exit, 2),
            'finalize_s': round(wall - t_last, 2),
        })
        window = [r for r in rows if t_first <= r['t'] <= t_last]
        if window:
            span = max(t_last - t_first, SAMPLE_INTERVAL)
            res['main_cpu_s'] = round(sum(r['main_cpu_s'] for r in window), 2)
            res['main_util'] = round(res['main_cpu_s'] / span, 3)
            res['avg_busy_cores'] = round(statistics.mean(r['busy_cores'] for r in window), 1)
    else:
        res['workers_seen'] = 0
    return res, rows


class Runner:
    def __init__(self, args, topo, out):
        self.args = args
        self.topo = topo
        self.out = out
        self.csv_path = os.path.join(out, 'results.csv')
        self.done = set()
        if os.path.exists(self.csv_path):
            with open(self.csv_path) as f:
                for row in csv.DictReader(f):
                    if row['status'] == 'ok':
                        self.done.add(row['key'])
        self.perf_ok = False
        self.wall1 = None
        for d in ('configs', 'logs', 'timelines', 'ini'):
            os.makedirs(os.path.join(out, d), exist_ok=True)
        self.turbo_ini_dir = os.path.join(out, 'ini', 'turbo')
        self.spawn_ini_dir = os.path.join(out, 'ini', 'spawn')
        os.makedirs(self.turbo_ini_dir, exist_ok=True)
        os.makedirs(self.spawn_ini_dir, exist_ok=True)
        with open(os.path.join(self.turbo_ini_dir, 'zz-phpstan-turbo.ini'), 'w') as f:
            f.write(f'extension={TURBO_SO}\n')
        with open(os.path.join(self.spawn_ini_dir, 'zz-phpstan-spawn.ini'), 'w') as f:
            # ForkParallelChecker falls back to spawn without pcntl_fork
            f.write('disable_functions=pcntl_fork\n')

    def env_for(self, cell):
        env = {k: v for k, v in os.environ.items() if not k.startswith('PHPSTAN_')}
        dirs = []
        if cell.turbo:
            dirs.append(self.turbo_ini_dir)
        if cell.mode == 'spawn':
            dirs.append(self.spawn_ini_dir)
        if dirs:
            # the leading empty entry keeps the default scan dir; the env survives the restart
            env['PHP_INI_SCAN_DIR'] = ':' + ':'.join(dirs)
        else:
            env.pop('PHP_INI_SCAN_DIR', None)
        return env

    def tmp_dir_for(self, cell):
        # One tmpDir for every full run, so each one schedules by the analysis times the
        # previous run recorded (AnalysisTimesStorage, which clear-result-cache keeps) -
        # the steady state of a user who ran PHPStan before. The smoke subset gets its
        # own, so its times don't replace the full corpus's.
        return os.path.join(self.out, 'phpstan-tmp', 'smoke' if cell.phase == 'smoke' else 'full')

    def config_for(self, cell):
        tmp = self.tmp_dir_for(cell)
        os.makedirs(tmp, exist_ok=True)
        base = os.path.splitext(os.path.basename(cell.config))[0]
        path = os.path.join(self.out, 'configs', f'{base}-{cell.mode}-t{int(cell.turbo)}-w{cell.width}-j{cell.job_size}.neon')
        with open(path, 'w') as f:
            f.write(
                'includes:\n'
                f'\t- {cell.config}\n'
                '\n'
                'parameters:\n'
                f'\ttmpDir: {tmp}\n'
                '\tparallel:\n'
                f'\t\tmaximumNumberOfProcesses: {cell.width}\n'
                f'\t\tjobSize: {cell.job_size}\n'
            )
        return path

    def run(self, cell, index, total, eta):
        if cell.key in self.done:
            return
        cfg = self.config_for(cell)
        env = self.env_for(cell)
        prefix = ['taskset', '-c', ','.join(map(str, cell.cpus))] if cell.cpus else []
        php = ['php', os.path.join(ROOT, 'bin', 'phpstan')]

        # also compiles this config's container, so the measured run finds it cached
        prep = subprocess.run(prefix + php + ['clear-result-cache', '-c', cfg, '-q'], cwd=ROOT, env=env,
                              capture_output=True, text=True)
        if prep.returncode != 0:
            log(f'  prepare failed: {prep.stderr.strip()[:500]}')
        times_files = glob.glob(os.path.join(self.tmp_dir_for(cell), '*-analysisTimes.dat'))
        if cell.phase == 'notimes':
            # a first run, or CI without the cache: the scheduler falls back to file sizes
            for path in times_files:
                os.unlink(path)
            times_files = []

        name = cell.key.replace('|', '_')
        stdout_path = os.path.join(self.out, 'logs', f'{name}.out')
        stderr_path = os.path.join(self.out, 'logs', f'{name}.err')
        perf_path = os.path.join(self.out, 'logs', f'{name}.perf')
        cmd = prefix + php + ['analyse', '-c', cfg, '--no-progress', '--error-format=raw', '-v', '--memory-limit=4G'] + cell.paths
        if self.perf_ok:
            cmd = ['perf', 'stat', '-x', ',', '-o', perf_path,
                   '-e', 'task-clock,context-switches,cpu-migrations,instructions:u,cycles:u', '--'] + cmd

        load1 = os.getloadavg()[0]
        tot0, steal0 = cpu_stat()
        ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        mem0 = meminfo_available_kb()
        mem_min = mem0
        ticks = []
        started_at = datetime.datetime.now().isoformat(timespec='seconds')
        log(f'[{index}/{total}] {cell.key}  (ETA rest ~{eta / 60:.0f} min)')
        with open(stdout_path, 'w') as so, open(stderr_path, 'w') as se:
            start = time.monotonic()
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=so, stderr=se)
            next_tick = start
            while proc.poll() is None:
                snap = proc_snapshot()
                desc = set(descendants(snap, proc.pid)) | {proc.pid}
                ticks.append((time.monotonic() - start, {p: snap[p] for p in desc if p in snap}))
                mem_min = min(mem_min, meminfo_available_kb())
                next_tick += SAMPLE_INTERVAL
                time.sleep(max(0.0, next_tick - time.monotonic()))
            wall = time.monotonic() - start
        ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
        tot1, steal1 = cpu_stat()

        with open(stderr_path) as f:
            stderr = f.read()
        with open(stdout_path) as f:
            errors = sum(1 for line in f if line.strip())

        row = {k: '' for k in FIELDS}
        row.update({
            'key': cell.key, 'phase': cell.phase, 'label': cell.label, 'mode': cell.mode,
            'turbo': int(cell.turbo), 'job_size': cell.job_size, 'width': cell.width, 'rep': cell.rep,
            'cpus': len(cell.cpus) if cell.cpus else self.topo['nproc'],
            'config': os.path.basename(cell.config),
            'times': int(bool(times_files)),
            'exit': proc.returncode,
            'wall_s': round(wall, 3),
            'user_s': round(ru1.ru_utime - ru0.ru_utime, 2),
            'sys_s': round(ru1.ru_stime - ru0.ru_stime, 2),
            'memavail_drop_mb': round((mem0 - mem_min) / 1024, 1),
            'errors': errors,
            'steal_pct': round(100 * (steal1 - steal0) / max(tot1 - tot0, 1), 2),
            'load1_before': round(load1, 2),
            'started_at': started_at,
        })
        row['cpu_s'] = round(row['user_s'] + row['sys_s'], 2)
        row.update(parse_phpstan_output(stderr))
        timeline_res, rows = analyse_timeline(ticks, proc.pid, wall)
        row.update(timeline_res)
        row.update(parse_perf(perf_path))

        # exit 0 = no errors, 1 = errors reported; anything else is a crash
        ok = proc.returncode in (0, 1) and 'main_peak_mb' in row and row['main_peak_mb'] != ''
        if ok and cell.width >= 2 and row.get('workers_reported') not in ('', None) and int(row['workers_reported']) < cell.width:
            log(f'  NOTE: asked for {cell.width} workers, PHPStan ran {row["workers_reported"]} (job-count or nproc bound)')
        if ok and cell.mode == 'spawn' and row.get('mechanism') == 'forked':
            log('  WARNING: spawn cell ran forked workers - disable_functions did not reach the process')
            ok = False
        if ok and cell.mode == 'fork' and cell.width >= 2 and row.get('mechanism') == 'spawned':
            log('  WARNING: fork cell ran spawned workers')
            ok = False
        row['status'] = 'ok' if ok else 'failed'

        with open(os.path.join(self.out, 'timelines', f'{name}.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['t', 'workers_alive', 'workers_running', 'running', 'busy_cores', 'main_util'],
                               extrasaction='ignore')
            w.writeheader()
            w.writerows(rows)

        new = not os.path.exists(self.csv_path)
        with open(self.csv_path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
        if ok:
            self.done.add(cell.key)
        log(f'  {row["status"]} exit={proc.returncode} wall={wall:.1f}s cpu={row["cpu_s"]}s '
            f'workers={row.get("workers_reported")}/{row.get("workers_seen")} {row.get("mechanism", "?")} '
            f'pss={row.get("tree_pss_mb")}MB main_util={row.get("main_util")} tail={row.get("tail_s")}s '
            f'errors={errors} steal={row["steal_pct"]}%'
            + (f' ipc={row.get("ipc")}' if row.get('ipc') else ''))
        if not ok:
            log(f'  stderr tail: {stderr.strip()[-800:]}')
        if cell.phase == 'sweep' and cell.width == 1 and ok:
            self.wall1 = wall
        return row


# ---------------------------------------------------------------- phases

def phase_env(out, topo):
    log('collecting environment')
    cmds = {
        'lscpu': 'lscpu',
        'lscpu-extended': 'lscpu --extended',
        'numactl': 'numactl -H',
        'free': 'free -m',
        'uname': 'uname -a',
        'os-release': 'cat /etc/os-release',
        'php-v': 'php -v',
        'php-m': 'php -m',
        'php-ini': 'php --ini',
        'git': f'git -C {ROOT} log -1 --format="%H %s"; git -C {ROOT} status --short | head -20',
        'cpufreq': 'cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor /sys/devices/system/cpu/cpu0/cpufreq/scaling_driver 2>&1; grep MHz /proc/cpuinfo | sort | uniq -c | head',
        'cpu-vulns': 'grep -r . /sys/devices/system/cpu/vulnerabilities/ 2>/dev/null',
        'mounts': 'df -h / /tmp; findmnt /tmp',
        'ulimit': 'ulimit -a',
        'compiler': 'c++ --version; php-config --version',
        'perf': 'perf --version; cat /proc/sys/kernel/perf_event_paranoid',
        'dmesg-cpu': 'dmesg 2>/dev/null | grep -iE "hypervisor|smpboot|pmu" | head -20',
    }
    with open(os.path.join(out, 'env.txt'), 'w') as f:
        for name, cmd in cmds.items():
            r = sh(cmd)
            f.write(f'===== {name}: {cmd}\n{r.stdout}{r.stderr}\n')
    with open(os.path.join(out, 'topology.json'), 'w') as f:
        json.dump(topo, f, indent=1)
    log(f'nproc={topo["nproc"]} physical cores={topo["physical"]} threads/core={topo["threads_per_core"]} '
        f'NUMA nodes={len(topo["nodes"]) or 1}')


def turbo_versions(env=None):
    reported = sh(['php', '-n', '-d', f'extension={TURBO_SO}', '-r', 'echo phpversion("phpstan_turbo");'], cwd=ROOT).stdout.strip()
    expected = sh(['php', '-r', 'echo require "vendor/turbo-extension-version.php";'], cwd=ROOT).stdout.strip()
    return reported, expected


def phase_build(args, out):
    if args.turbo_build != 'skip':
        jobs = str(os.cpu_count() or 4)
        target = ['pgo'] if args.turbo_build == 'pgo' else []
        log(f'building turbo ({args.turbo_build}), make -j{jobs} - takes a few minutes')
        t0 = time.monotonic()
        with open(os.path.join(out, 'turbo-build.log'), 'w') as f:
            r = subprocess.run(['make', '-C', 'turbo-ext', f'-j{jobs}'] + target, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        if r.returncode != 0:
            sys.exit(f'turbo build failed, see {out}/turbo-build.log')
        # sync vendor/turbo-extension-version.php with the binary's version (as `make build-turbo` does)
        sh(['php', 'build/generate-turbo-manifest.php'], cwd=ROOT)
        log(f'turbo built in {time.monotonic() - t0:.0f}s')
    reported, expected = turbo_versions()
    log(f'turbo reports {reported!r}, enabler expects {expected!r}')
    if (not reported or reported != expected or reported == 'dev') and not args.allow_inactive_turbo:
        sys.exit('turbo would be inactive (missing binary, version mismatch, or a checkout without git history - '
                 'clone without --depth). Fix that, or pass --allow-inactive-turbo to measure without it.')


def preflight(runner):
    r = sh(['php', '-r', 'echo (int) (function_exists("pcntl_fork") && function_exists("posix_kill"));'])
    if r.stdout.strip() != '1':
        sys.exit('pcntl/posix missing: forked workers (the default path) would not be measured')
    r = sh(['php', '-r', 'echo (int) extension_loaded("xdebug") . (int) extension_loaded("pcov");'])
    if r.stdout.strip() != '00':
        log('NOTE: xdebug or pcov is loaded; the restart strips it, but better uninstall it')
    if not os.path.exists(os.path.join(ROOT, 'vendor', 'autoload.php')):
        sys.exit('run composer install first')
    if shutil.which('perf'):
        probe = sh(['perf', 'stat', '-x', ',', '-e', 'instructions:u,cycles:u', '--', 'true'])
        runner.perf_ok = probe.returncode == 0 and '<not supported>' not in probe.stderr and '<not counted>' not in probe.stderr
        log(f'perf counters: {"available" if runner.perf_ok else "not available here: " + probe.stderr.strip()[:200]}')
    else:
        log('perf not installed (linux-tools): no instructions/IPC split')


def run_cells(runner, cells, wall1_fallback):
    todo = [c for c in cells if c.key not in runner.done]
    for i, cell in enumerate(todo, 1):
        wall1 = runner.wall1 or wall1_fallback
        eta = sum(estimate_seconds(c, wall1) for c in todo[i - 1:])
        runner.run(cell, i, len(todo), eta)


def load_wall1(runner):
    if not os.path.exists(runner.csv_path):
        return None
    with open(runner.csv_path) as f:
        for row in csv.DictReader(f):
            if row['phase'] == 'sweep' and row['width'] == '1' and row['status'] == 'ok':
                return float(row['wall_s'])
    return None


# ---------------------------------------------------------------- summary

def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def med(rows, field):
    vals = [num(r[field]) for r in rows if num(r[field]) is not None]
    return statistics.median(vals) if vals else None


def fmt(v, digits=1):
    if v is None:
        return '-'
    if isinstance(v, float) and abs(v) >= 1e9:
        return f'{v / 1e9:.1f}G'
    return f'{v:.{digits}f}'


def group(rows, *fields):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[f] for f in fields), []).append(r)
    return groups


def width_table(rows, title):
    by_w = group(rows, 'width')
    widths = sorted(int(w[0]) for w in by_w)
    if not widths:
        return [], {}
    meds = {}
    for w in widths:
        g = by_w[(str(w),)]
        meds[w] = {f: med(g, f) for f in ('wall_s', 'cpu_s', 'tree_pss_mb', 'main_peak_mb', 'worker_peak_mb',
                                          'memavail_drop_mb', 'main_util', 'tail_s', 'finalize_s', 't_first_worker_s',
                                          'avg_busy_cores', 'instructions', 'ipc', 'steal_pct', 'workers_reported')}
        walls = [num(r['wall_s']) for r in g]
        meds[w]['n'] = len(g)
        meds[w]['spread'] = (max(walls) - min(walls)) / statistics.median(walls) * 100 if len(walls) > 1 else 0
    w1 = meds.get(1, {})
    lines = [f'### {title}', '',
             '| W | n | wall s | ±% | speedup | eff | CPU-s | CPU×W1 | instr×W1 | IPC | busy cores | tree PSS MB | MB/worker | main peak MB | worker peak MB | main util | boot s | tail s | finalize s | steal % |',
             '|' + '---|' * 20]
    for w in widths:
        m = meds[w]
        speed = w1.get('wall_s') / m['wall_s'] if w1.get('wall_s') and m['wall_s'] else None
        eff = speed / w if speed else None
        cpu_x = m['cpu_s'] / w1['cpu_s'] if w1.get('cpu_s') and m['cpu_s'] else None
        ins_x = m['instructions'] / w1['instructions'] if w1.get('instructions') and m['instructions'] else None
        per_worker = m['tree_pss_mb'] / w if m['tree_pss_mb'] and w > 1 else None
        lines.append('| ' + ' | '.join([
            str(w), str(m['n']), fmt(m['wall_s'], 2), fmt(m['spread'], 1), fmt(speed, 2), fmt(eff, 2),
            fmt(m['cpu_s'], 0), fmt(cpu_x, 2), fmt(ins_x, 2), fmt(m['ipc'], 3), fmt(m['avg_busy_cores'], 1),
            fmt(m['tree_pss_mb'], 0), fmt(per_worker, 0), fmt(m['main_peak_mb'], 0), fmt(m['worker_peak_mb'], 0),
            fmt(m['main_util'], 2), fmt(m['t_first_worker_s'], 1), fmt(m['tail_s'], 1), fmt(m['finalize_s'], 1),
            fmt(m['steal_pct'], 1),
        ]) + ' |')
    lines.append('')
    return lines, meds


def knee_lines(meds):
    widths = sorted(w for w in meds if meds[w]['wall_s'])
    if len(widths) < 3:
        return []
    best_w = min(widths, key=lambda w: meds[w]['wall_s'])
    best = meds[best_w]['wall_s']
    lines = ['#### Where it stops paying', '',
             f'Fastest median: **W={best_w}, {best:.2f} s**.', '']
    for pct in (2, 3, 5, 10):
        w = next(w for w in widths if meds[w]['wall_s'] <= best * (1 + pct / 100))
        lines.append(f'- smallest W within {pct} % of the fastest: **{w}** ({meds[w]["wall_s"]:.2f} s, '
                     f'{fmt(meds[w]["cpu_s"], 0)} CPU-s vs {fmt(meds[best_w]["cpu_s"], 0)} at W={best_w})')
    lines += ['', 'Marginal value of each step (wall saved per added worker, and CPU-s paid per wall-second saved):', '',
              '| step | wall saved | % saved per +1 worker | CPU-s per s saved | PSS MB per +1 worker |', '|---|---|---|---|---|']
    for a, b in zip(widths, widths[1:]):
        if b < 8:
            continue
        ma, mb = meds[a], meds[b]
        saved = ma['wall_s'] - mb['wall_s']
        pct = saved / ma['wall_s'] * 100 / (b - a)
        cpu = (mb['cpu_s'] - ma['cpu_s']) / saved if saved > 0 and mb['cpu_s'] and ma['cpu_s'] else None
        pss = (mb['tree_pss_mb'] - ma['tree_pss_mb']) / (b - a) if mb['tree_pss_mb'] and ma['tree_pss_mb'] else None
        lines.append(f'| {a}→{b} | {saved:+.2f} s | {pct:+.2f} % | {fmt(cpu, 1) if saved > 0 else "never"} | {fmt(pss, 0)} |')
    pts = [(w, meds[w]['tree_pss_mb']) for w in widths if w >= 2 and meds[w]['tree_pss_mb']]
    if len(pts) >= 3:
        n = len(pts)
        sx = sum(p[0] for p in pts)
        sy = sum(p[1] for p in pts)
        sxx = sum(p[0] ** 2 for p in pts)
        sxy = sum(p[0] * p[1] for p in pts)
        slope = (n * sxy - sx * sy) / (n * sxx - sx ** 2)
        lines += ['', f'Tree PSS fit (W≥2): **{slope:.0f} MB per worker + {(sy - slope * sx) / n:.0f} MB**.']
    lines.append('')
    return lines


def phase_summary(out, topo):
    path = os.path.join(out, 'results.csv')
    if not os.path.exists(path):
        log('no results to summarize')
        return
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r['status'] == 'ok']
    lines = [f'# Many-core benchmark: {socket.gethostname()}', '',
             f'- nproc {topo["nproc"]}, physical cores {topo["physical"]}, threads/core {topo["threads_per_core"]}, '
             f'NUMA nodes {len(topo["nodes"]) or 1}',
             f'- commit {sh(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"]).stdout.strip()}, '
             f'{sh(["php", "-r", "echo PHP_VERSION;"]).stdout.strip()}',
             f'- CPU: {sh("lscpu | grep -m1 \"Model name\" | cut -d: -f2").stdout.strip()}', '',
             'W = workers asked for (maximumNumberOfProcesses). speedup/eff against W=1. CPU×W1 = total CPU over serial '
             'CPU (duplicated work + contention); instr×W1 splits off the duplicated work, IPC the contention. '
             'main util = CPU share of one core the main process used while workers ran (near 1.0 = main is the '
             'bottleneck). tail = first worker exit → last worker exit. finalize = last worker exit → process end. '
             'Medians over reps; ±% = (max-min)/median of wall.', '']

    errs = group(rows, 'config')
    for (config,), g in errs.items():
        full = [r for r in g if r['phase'] not in ('smoke',)]
        counts = sorted({r['errors'] for r in full})
        if len(counts) > 1:
            lines += [f'**WARNING: {config} reported different error counts across cells: {counts}** — '
                      'a parallel-analysis correctness problem, look at logs/.', '']
        elif counts:
            lines += [f'{config}: every full run reported the same {counts[0]} errors (results identical across '
                      'widths, modes and turbo on/off).', '']

    titles = {
        'sweep': 'Sweep: fork + turbo (the AUTO_PROCESSES_LIMIT curve)',
        'spawn': 'Spawn without turbo (phar without turbo, Windows, no pcntl)',
        'jobsize': 'jobSize 10 (compare against the sweep rows at the same W, jobSize 20)',
        'notimes': 'No recorded analysis times (compare against the sweep rows at the same W, which had them)',
    }
    for phase in ('sweep', 'spawn', 'jobsize', 'notimes'):
        prow = [r for r in rows if r['phase'] == phase]
        if not prow:
            continue
        table, meds = width_table(prow, titles[phase])
        lines += table
        if phase == 'sweep':
            lines += knee_lines(meds)

    for phase, title in (('smt', 'SMT yield at W = physical cores'), ('numa', 'NUMA placement')):
        prow = [r for r in rows if r['phase'] == phase]
        if not prow:
            continue
        lines += [f'### {title}', '', '| placement | W | n | wall s | CPU-s | IPC | tree PSS MB |', '|---|---|---|---|---|---|---|']
        for (label,), g in group(prow, 'label').items():
            lines.append(f'| {label} | {g[0]["width"]} | {len(g)} | {fmt(med(g, "wall_s"), 2)} | {fmt(med(g, "cpu_s"), 0)} | '
                         f'{fmt(med(g, "ipc"), 3)} | {fmt(med(g, "tree_pss_mb"), 0)} |')
        lines.append('')
        if phase == 'smt':
            sweep_p = [r for r in rows if r['phase'] == 'sweep' and r['width'] == str(topo['physical'])]
            sweep_2p = [r for r in rows if r['phase'] == 'sweep' and r['width'] == str(topo['nproc'])]
            if sweep_p:
                lines.append(f'Unpinned W={topo["physical"]} on all {topo["nproc"]} CPUs: {fmt(med(sweep_p, "wall_s"), 2)} s. '
                             f'W={topo["nproc"]}: {fmt(med(sweep_2p, "wall_s"), 2)} s.')
            g = group(prow, 'label')
            spread, packed = g.get(('one-thread-per-core',)), g.get(('both-threads-half-cores',))
            if spread and packed:
                # same W: packed runs on half the cores, so 2 × spread/packed is what a core
                # with both threads busy delivers relative to one thread (1.0 = SMT worthless)
                lines.append(f'SMT yield per core: **{2 * med(spread, "wall_s") / med(packed, "wall_s"):.2f}×** '
                             '(5950X measured 1.49×, Kaby Lake laptop 1.23×).')
            lines.append('')

    failed = []
    with open(path) as f:
        failed = [r['key'] for r in csv.DictReader(f) if r['status'] != 'ok']
    if failed:
        lines += ['### Failed cells', ''] + [f'- {k}' for k in failed] + ['']

    text = '\n'.join(lines)
    with open(os.path.join(out, 'summary.md'), 'w') as f:
        f.write(text)
    print(text)


def make_tarball(out):
    tar_path = out.rstrip('/') + '.tar.gz'
    with tarfile.open(tar_path, 'w:gz') as tar:
        tar.add(out, arcname=os.path.basename(out.rstrip('/')),
                filter=lambda ti: None if '/phpstan-tmp' in ti.name else ti)
    log(f'results packed into {tar_path} ({os.path.getsize(tar_path) / 1048576:.1f} MB) - copy that off the box')


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', help='results directory (re-use one to resume)')
    ap.add_argument('--phases', default=','.join(ALL_PHASES), help='comma-separated subset of: ' + ','.join(ALL_PHASES))
    ap.add_argument('--skip', default='', help='comma-separated phases to leave out')
    ap.add_argument('--widths', help='override the sweep widths, e.g. 1,16,32')
    ap.add_argument('--reps', type=int, default=3, help='repetitions per width (default 3)')
    ap.add_argument('--single-below', type=int, default=4, help='widths up to this run once (default 4)')
    ap.add_argument('--turbo-build', choices=['pgo', 'plain', 'skip'], default='pgo')
    ap.add_argument('--allow-inactive-turbo', action='store_true')
    ap.add_argument('--wall1-guess', type=float, default=250.0, help='serial wall guess in s for the ETA until W=1 ran')
    ap.add_argument('--plan', action='store_true', help='print the cells and an estimate, run nothing')
    args = ap.parse_args()

    topo = topology()
    out = os.path.abspath(args.out or os.path.join(ROOT, 'bench-results', f'{socket.gethostname()}-{datetime.date.today()}'))
    phases = [p for p in args.phases.split(',') if p and p not in args.skip.split(',')]
    unknown = set(phases) - set(ALL_PHASES)
    if unknown:
        sys.exit(f'unknown phases: {unknown}')
    cells = plan(args, topo)

    if args.plan:
        total = 0
        for p in phases:
            for c in cells.get(p, []):
                est = estimate_seconds(c, args.wall1_guess)
                total += est + 2
                print(f'{c.key:70s} cpus={len(c.cpus) if c.cpus else topo["nproc"]:4d}  ~{est:5.0f}s')
        build = {'pgo': 420, 'plain': 180, 'skip': 0}[args.turbo_build] if 'build' in phases else 0
        print(f'\nnproc={topo["nproc"]} physical={topo["physical"]} nodes={len(topo["nodes"]) or 1}; '
              f'~{total / 60:.0f} min of runs + ~{build / 60:.0f} min turbo build (serial wall guess {args.wall1_guess:.0f}s)')
        return

    os.makedirs(out, exist_ok=True)
    log(f'results in {out}')
    with open(os.path.join(out, 'invocation.txt'), 'a') as f:
        f.write(f'{datetime.datetime.now().isoformat()} {" ".join(sys.argv)}\n')

    if 'env' in phases:
        phase_env(out, topo)
    if 'build' in phases:
        phase_build(args, out)
    runner = Runner(args, topo, out)
    preflight(runner)
    if 'env' in phases:
        r = sh(['php', 'bin/phpstan', 'diagnose', '-c', runner.config_for(Cell('env', 'env', topo['nproc'], 0))],
               cwd=ROOT, env=runner.env_for(Cell('env', 'env', 1, 0)))
        with open(os.path.join(out, 'diagnose.txt'), 'w') as f:
            f.write(r.stdout + r.stderr)
    runner.wall1 = load_wall1(runner)

    for phase in ('smoke', 'warmup', 'sweep', 'spawn', 'smt', 'jobsize', 'numa', 'notimes'):
        if phase not in phases or not cells[phase]:
            continue
        log(f'=== phase {phase}: {len(cells[phase])} cells')
        run_cells(runner, cells[phase], args.wall1_guess)
        if phase == 'smoke':
            bad = [c for c in cells['smoke'] if c.key not in runner.done]
            if bad:
                sys.exit('smoke run failed, see logs/ - fix before spending the box time')

    if 'summary' in phases:
        phase_summary(out, topo)
        make_tarball(out)


if __name__ == '__main__':
    main()
