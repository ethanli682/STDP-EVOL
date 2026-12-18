"""PBS and Balsam job submission (Argonne clusters: Polaris, Aurora).

Contributed by Paul Coffman (Argonne). Every site setting lives in the run yaml,
under main: pbs: and main: balsam: (see task_FindSeq.yaml for the Argonne example),
so no account, path or module name is written into the code.

GA.py and the task files call:
    scheduler_flags(args)                -> extra command-line flags, only the ones switched on
    SubmitSchedulerJob(args, params, ...) -> submit the next job through PBS or Balsam
    restart_on_stop(args, params)        -> may a stopped job submit its own replacement
"""
import os
import subprocess
from datetime import datetime


def scheduler_flags(args):
    """Command-line flags for the PBS and Balsam modes, passed on only when switched on.

    Tasks that do not support these modes do not know the flags, so passing them
    always (even as 'False') made those tasks stop with 'unrecognized arguments'.
    """
    flags = []
    if getattr(args, 'pbs', False):
        flags += ['--pbs', 'True']
    if getattr(args, 'balsam', False):
        flags += ['--balsam', 'True']
    return flags


def _site_block(params, name):
    block = (params or {}).get('main', {}).get(name)
    if not isinstance(block, dict):
        raise ValueError(f"--{name} True needs a 'main: {name}:' block in the yaml (see task_FindSeq.yaml)")
    return block


def _required(block, name, key):
    value = block.get(key)
    if value is None or str(value).strip() == '':
        raise ValueError(f"yaml main: {name}: is missing '{key}'")
    return value


def minutes_to_hhmmss(total_minutes):
    total_seconds = int(total_minutes * 60)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def pbs_walltime(params, agent_job, genes_per_job=None):
    """Agent jobs get a fixed walltime; task jobs get minutes_per_gene for each gene run they
    do (genes x repeats), capped at task_max_minutes, so short jobs get through the queue sooner.
    genes_per_job=None (gene count not known, e.g. a task restarting itself) gives the cap."""
    pbs = _site_block(params, 'pbs')
    if agent_job:
        return str(pbs.get('agent_walltime', '02:00:00'))
    per_gene = float(pbs.get('task_minutes_per_gene', 15))
    cap = float(pbs.get('task_max_minutes', 4300))
    if genes_per_job is None:
        return minutes_to_hhmmss(cap)
    need = max(int(genes_per_job), 1) * per_gene
    if need > cap:
        # a task saves its results only at the end and a restart begins again at the first gene,
        # so a job cut at the cap never finishes
        print(f'PBS WARNING: {genes_per_job} genes x {per_gene:g} min = {need:g} min, but walltime is capped at '
              f'{cap:g} min (task_max_minutes); this task job will be cut before it finishes', flush=True)
    return minutes_to_hhmmss(min(need, cap))


def restart_on_stop(args, params):
    """Should a job that receives SIGTERM submit its own replacement?

    PBS reruns a preempted job itself (#PBS -r y) and Balsam retries timed-out jobs, so a
    replacement submitted from the stop handler as well would leave two copies of one agent
    writing the same files (the bug fixed for SLURM on 2026-10-18). Default False; set
    restart_on_stop: true under main: pbs: or main: balsam: if your site does not rerun jobs.
    """
    name = 'pbs' if getattr(args, 'pbs', False) else 'balsam'
    block = ((params.get('main') or {}).get(name) or {}) if isinstance(params, dict) else {}
    return bool(block.get('restart_on_stop', False))


def SubmitSchedulerJob(args, params, run_process, prefix, agent_job, log_resource, genes_per_job=None):
    """Submit run_process through PBS (args.pbs) or Balsam (args.balsam).

    Shared by GA.py and the tasks. prefix names the job (e.g. 'T_GA_'); agent_job picks the
    walltime rule; log_resource ('Main_resource' or 'Task_resource') gives the log folder.
    """
    args_text = str(run_process).replace('[', '').replace(']', '').replace('\', \'', ' ').replace('\'', '')
    if not getattr(args, 'pbs', False):
        return SubmitBalsamJob(params, prefix + 'agent', args.agent_idx, args_text)
    os.makedirs(args.path + '/scripts/', exist_ok=True)
    script_path = args.path + '/scripts/Agent_idx_' + str(args.agent_idx) + '_Task_' + str(args.agent_test_num)
    script_path += '_Epoch_' + str(args.epoch) + '.sh'
    job_name = args.path.split('/')[-1] or args.path.split('/')[-2]
    jobTime = pbs_walltime(params, agent_job=agent_job, genes_per_job=genes_per_job)
    print(f'PBS job {prefix}{job_name}{args.agent_idx} genes={genes_per_job} walltime={jobTime}', flush=True)
    script = PBSScript(
        params,
        jobName=prefix + job_name + str(args.agent_idx),
        jobTime=jobTime,
        output_path=args.path + params['main'][log_resource]['path'],
        command=pbs_python(params) + ' ' + args_text,
    )
    SubmitPBSJob(script, script_path)


def PBSScript(params, jobName, jobTime, output_path='logs_', command='echo "Hello World!"'):
    """Return the text of a PBS job script built from the yaml block main: pbs:."""
    pbs = _site_block(params, 'pbs')
    account = _required(pbs, 'pbs', 'account')
    workdir = _required(pbs, 'pbs', 'workdir')

    returnText = '#!/bin/bash\n'
    returnText += '#PBS -l select=' + str(pbs.get('select', '1')) + '\n'
    returnText += '#PBS -l walltime=' + jobTime + '\n'
    if pbs.get('filesystems'):
        returnText += '#PBS -l filesystems=' + str(pbs['filesystems']) + '\n'
    if pbs.get('queue'):
        returnText += '#PBS -q ' + str(pbs['queue']) + '\n'
    returnText += '#PBS -r y\n'
    returnText += '#PBS -A ' + str(account) + '\n'
    returnText += '#PBS -N ' + jobName + '\n'
    returnText += '#PBS -o ' + output_path + '/\n'
    returnText += '#PBS -e ' + output_path + '/\n'

    for line in pbs.get('setup', []) or []:
        returnText += str(line) + '\n'
    returnText += 'cd ' + str(workdir) + '\n'
    for line in pbs.get('activate', []) or []:
        returnText += str(line) + '\n'
    returnText += 'export OPENBLAS_NUM_THREADS=1\n'

    # make sure that the directory exists
    if not os.path.exists(output_path):
        os.makedirs(output_path, exist_ok=True)

    # for debugging and diagnostics logging
    returnText += 'echo "-------------1---------------"\n'
    returnText += 'echo "Job ID is: $PBS_JOBID"\n'
    returnText += 'echo "Job name is: ' + jobName + '"\n'
    returnText += 'echo "-------------2---------------"\n'
    returnText += 'if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi; '
    returnText += 'elif command -v xpu-smi >/dev/null 2>&1; then xpu-smi discovery; '
    returnText += 'else echo "no GPU tool found (CPU node)"; fi\n'
    returnText += 'echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES ZE_AFFINITY_MASK=$ZE_AFFINITY_MASK"\n'
    returnText += 'echo "-------------3---------------"\n'

    # job start message + timestamp
    returnText += 'echo "Job started!"\n'
    returnText += 'date\n'
    returnText += 'echo "-----------------------------"\n'
    returnText += command + '\n'
    returnText += 'EXIT_STATUS=$?\n'
    returnText += 'if [ $EXIT_STATUS -ne 0 ]; then\n'
    returnText += '    echo "Python script failed with exit status: $EXIT_STATUS"\n'
    returnText += 'fi\n'
    # job end message + timestamp
    returnText += 'echo "Job ended!"\n'
    returnText += 'date\n'
    returnText += 'echo "-----------------------------"\n'
    returnText += 'exit $EXIT_STATUS\n'   # so PBS records a failed run as failed
    return returnText


def SubmitPBSJob(pbsScript, scriptPath):
    """Write the PBS script to scriptPath and submit it with qsub; return the job id or None."""
    with open(scriptPath, 'w') as file:
        file.write(pbsScript)
    try:
        out = subprocess.run(['qsub', scriptPath], capture_output=True, text=True)
    except OSError as e:
        print(f'SubmitPBSJob: qsub {scriptPath} could not run: {e}', flush=True)
        return None
    if out.returncode != 0:
        print(f'SubmitPBSJob: qsub {scriptPath} failed ({out.returncode}): {out.stderr.strip()}', flush=True)
        return None
    job_id = out.stdout.strip()
    print(f'SubmitPBSJob: {job_id} <- {scriptPath}', flush=True)
    return job_id


def pbs_python(params):
    return str(_site_block(params, 'pbs').get('python', 'python3'))


def SubmitBalsamJob(params, jobPrefix, agent_idx, args_text):
    """Create a Balsam job that runs args_text with the python from main: balsam: python."""
    try:
        from balsam.api import Job
    except ImportError as e:
        # without this, --balsam True quietly ran the job on the local machine instead
        raise RuntimeError('--balsam True but the balsam package is not installed') from e
    balsam = _site_block(params, 'balsam')
    site_name = _required(balsam, 'balsam', 'site_name')
    python = _required(balsam, 'balsam', 'python')
    jobName = jobPrefix + str(agent_idx) + '-' + datetime.now().strftime("%d-%m-%Y-%H-%M-%S-%f")
    return Job.objects.create(
        site_name=site_name,
        app_id=balsam.get('app_id', 'ParaHadesApp'),
        workdir=f"workdir-{jobName}",
        parameters={"command": str(python) + " " + args_text},
        tags={"workflow": balsam.get('app_id', 'ParaHadesApp')},
        node_packing_count=int(balsam.get('node_packing_count', 1)),
        gpus_per_rank=int(balsam.get('gpus_per_rank', 0)),
        ranks_per_node=int(balsam.get('ranks_per_node', 1)),
        threads_per_rank=int(balsam.get('threads_per_rank', 1)),
    )