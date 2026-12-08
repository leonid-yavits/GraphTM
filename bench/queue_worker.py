# Minimal job queue for the two CPU lanes. Jobs are "stage task" lines in results/queue.txt.
# A worker takes the first job whose prerequisites are met (final, ctrl, perm need a complete selection).
import fcntl, os, sys, subprocess, time, json
sys.path.insert(0, './bench')
Q = './results/queue.txt'
TU = {'MUTAG', 'PTC', 'PROTEINS', 'NCI1', 'IMDBBINARY', 'IMDBMULTI'}


def complete(task):
    f = f'./results/fptm_study/select/{task}.jsonl'
    n = sum(1 for _ in open(f)) if os.path.exists(f) else 0
    return n >= (180 if task in TU else 270)


def take():
    with open(Q, 'r+') as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        jobs = [l.strip() for l in fh if l.strip()]
        for i, j in enumerate(jobs):
            st, t = j.split()
            if st in ('final', 'ctrl', 'perm') and not complete(t):
                continue
            rest = jobs[:i] + jobs[i + 1:]
            fh.seek(0); fh.truncate(); fh.write('\n'.join(rest) + ('\n' if rest else ''))
            return st, t, len(rest)
        return None, None, len(jobs)


while True:
    st, t, left = take()
    if st is None:
        if left == 0:
            break
        time.sleep(60); continue
    print(time.strftime('%H:%M'), 'start', st, t, 'left', left, flush=True)
    if st == 'gtm_extra':
        tasks = ('Synth-spacing,Ecoli-shuf,MouseTATA-shuf,HumanNonTATA-shuf,Ecoli-native,Bsub-native,MouseTATA-native'
                 if t == 'seeds' else 'MUTAG,PTC,PROTEINS,NCI1,IMDBBINARY,IMDBMULTI,Synth-spacing,Ecoli-shuf,'
                 'MouseTATA-shuf,HumanNonTATA-shuf,Ecoli-native,Bsub-native,MouseTATA-native')
        subprocess.run([sys.executable, '-W', 'ignore', 'bench/gtm_extra.py', t, tasks], stdout=subprocess.DEVNULL)
    stages = [] if st == 'gtm_extra' else (['flat_select', 'flat_final'] if st == 'flat' else [st])
    for s in stages:
        subprocess.run([sys.executable, '-W', 'ignore', 'bench/fptm_study.py', s, t], stdout=subprocess.DEVNULL)
    print(time.strftime('%H:%M'), 'done', st, t, flush=True)
