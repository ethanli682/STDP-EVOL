import os
import shlex

# This function retuen a text with the slurm script
def SlurmScript(jobName, 
                jobTime = '00-23:55:55', 
                jobMemory='32768', 
                output_path='logs_', 
                jobCPUs=16, jobGPUs=0,
                excludeNodes = [],
                condaEnv = 'Para-HADES',
                partition = 'preempt',
                command = 'echo "Hello World!"',
                scriptName = 'script.sh',
                nextTask = '',
                extra_pythonpath = '',
                run_mode = 'conda',
                conda_sh = '/cluster/home/eli08/miniconda3/etc/profile.d/conda.sh',
                constraint = None,
                singularity_image = '/cluster/tufts/levinlab/hhazan01/singularity/delayW.sif',
                ):

      run_mode = str(run_mode).strip().lower()
      if run_mode not in ('conda', 'singularity'):
            raise ValueError(f"Unsupported Slurm run_mode: {run_mode!r}")
      use_conda = (run_mode == 'conda')

      
      # The queue name must start with a registered project tag (hpc skill, "Job
      # naming") so squeue and the watchers can tell whose job it is. Callers
      # pass 'A_<run>' / 'T_<run>'; the tag is added here, once, for all of them.
      # Only the queue name changes: the log file below keeps the caller's name.
      job_tags = ('HADES-', 'CoGame-', 'LLM-', 'Maze-', 'DHH-', 'Maint-', 'Sched-')
      queueName = jobName if str(jobName).startswith(job_tags) else 'HADES-' + str(jobName)

      returnText = '#!/bin/bash\n'
      returnText += '#SBATCH --job-name=' + queueName + '\n'
      returnText += '#SBATCH --time=' + jobTime + '\n'
      returnText += '#SBATCH --mem=' + jobMemory + '\n'

      # make sure that the directory exists
      if not os.path.exists(output_path):
            os.makedirs(output_path, exist_ok=True)
      returnText += '#SBATCH --output=' + output_path + "/" + jobName + '.%j.out\n'
      # returnText += '#SBATCH --error=' + output_path + "/" + jobName + '.%j.err\n'
      # returnText += '#SBATCH --nodes=' + str(jobNodes) + "\n"
      # returnText += '#SBATCH --ntasks-per-node=' + str(jobTasks) + "\n"
      returnText += '#SBATCH --cpus-per-task=' + str(jobCPUs) + '\n'
      # returnText += '#SBATCH --threads-per-core=' + str(theadsPerCore) + '\n'
      
      # The partition asked for in the yaml is what we submit to. Previously any
      # job with gpu>0 was forced onto the 'gpu' partition, silently overriding a
      # yaml that said 'preempt'; the preempt partition has its own GPU pool, so
      # honour the request and only fall back to 'gpu' when nothing was asked for.
      requested_partition = (str(partition).strip() if partition is not None else '')
      if jobGPUs > 0:
         returnText += '#SBATCH --gres=gpu:' + str(jobGPUs) + '\n'
         if requested_partition == '':
               requested_partition = 'gpu'
      elif requested_partition == '':
         requested_partition = 'batch'
      returnText += '#SBATCH --partition=' + requested_partition + '\n'

      # The QOS must be asked for explicitly. The account's default QOS is
      # 'normal', so '--partition=preempt' on its own runs the job under the
      # normal QOS and the normal QOS limits -- which is why these jobs looked
      # like they were on the normal partition. Only '--qos=preempt' gives the
      # preempt limits (cpu=1000, mem=10000G, separate GPU pool).
      if requested_partition == 'preempt':
         returnText += '#SBATCH --qos=preempt\n'
      returnText += '#SBATCH --export=ALL \n'

      # Node type. The same seed gives different results on different CPU types,
      # so every CPU job runs on one type: sapphirerapids, the bulk of batch and
      # preempt (hpc skill, cluster.md). constraint=None means that default for
      # CPU jobs and nothing for GPU jobs (a GPU job passes its VRAM label);
      # constraint='' turns the line off.
      if constraint is None:
            constraint = '' if int(jobGPUs) > 0 else 'sapphirerapids'
      if str(constraint).strip():
            returnText += '#SBATCH --constraint=' + str(constraint).strip() + '\n'
           

      #exclude the following nodes
      if len(excludeNodes) > 0:
            returnText += '#SBATCH --exclude=' + excludeNodes + '\n'

      # ------------------------------------------------------------------
      # Requeue wiring.
      #
      # '--requeue' makes this job eligible to be put back into the queue and
      # restarted from the top of this same script, under the SAME job id. On
      # the preempt partition SLURM's PreemptMode is REQUEUE, so this flag is
      # the ONLY thing that brings a preempted job back: without it preemption
      # simply cancels the job and it never returns.
      if nextTask or requested_partition == 'preempt':
            returnText += '#SBATCH --requeue\n'

      # Ask for an advance warning 30 seconds before the walltime limit runs
      # out. 'B:' sends that warning to this batch shell only and not to the
      # child process, so the handler below decides what to forward.
      #
      # This used to ask for SIGTERM. SIGTERM still arrives when the job is
      # actually killed, but it cannot tell a walltime stop apart from an
      # 'scancel' by the user. SIGUSR1 is sent by the walltime warning and by
      # nothing else, which is what makes those two cases distinguishable.
      # NOTE: every #SBATCH line must appear before the first shell command.
      returnText += '#SBATCH --signal=B:USR1@30\n'

      # Requeued jobs keep the SAME job id, so '%j' in --output resolves to the
      # same file on every restart. Without append mode SLURM truncates it and
      # each preemption erases the previous attempt's log. Every job here is
      # '--requeue' on 'preempt', so this is the difference between having a
      # failure trail and guessing.
      returnText += '#SBATCH --open-mode=append\n'

      # Clean STOP switch: if a sentinel file exists in the experiment
      # directory, neither the requeue path nor the normal-completion path
      # continues the chain, so the self-perpetuating chain can be halted
      # without SIGKILL. The sentinel path is derived from nextTask
      # (<exp>/scripts/<script>.sh -> <exp>/STOP); when nextTask is empty it
      # stays empty and no guard is added.
      stop_sentinel = ''
      if nextTask:
            stop_sentinel = os.path.dirname(os.path.dirname(nextTask.rstrip('/'))) + '/STOP'

      returnText += '\n'

      # Kill-safe signal handling.
      #
      # Preemption on this cluster runs with GraceTime=0, meaning SIGTERM and
      # SIGKILL arrive back-to-back with no gap, so no handler can be counted
      # on to run. A preempted job is brought back by SLURM itself (the
      # '--requeue' flag above plus PreemptMode=REQUEUE), which restarts this
      # script from the top under the same job id. The handlers below exist
      # for the walltime case, where SLURM does send an advance warning.
      #
      # These handlers deliberately no longer run 'sbatch'. With '--requeue'
      # set, SLURM already brings this job back, so submitting a successor as
      # well would leave two jobs doing the same work. 'scontrol requeue'
      # keeps it to exactly one. The normal-completion path further down still
      # uses 'sbatch', because that is the chain advancing after a successful
      # run rather than a restart of the same work.
      if nextTask:
            returnText += 'STOP_SENTINEL="' + stop_sentinel + '"\n'
            returnText += 'WALLTIME=0\n'
            returnText += 'RESTART_COUNT="${SLURM_RESTART_COUNT:-0}"\n'
            returnText += 'MAX_RESTARTS=100\n'
            returnText += '\n'
            returnText += 'requeue_self() {\n'
            returnText += '    if [ -n "$STOP_SENTINEL" ] && [ -f "$STOP_SENTINEL" ]; then\n'
            returnText += '        echo "STOP sentinel present; not requeueing."\n'
            returnText += '        return 0\n'
            returnText += '    fi\n'
            returnText += '    if [ "$RESTART_COUNT" -ge "$MAX_RESTARTS" ]; then\n'
            returnText += '        echo "Restart count $RESTART_COUNT reached the cap of $MAX_RESTARTS; not requeueing."\n'
            returnText += '        return 0\n'
            returnText += '    fi\n'
            returnText += '    echo "Requeueing job $SLURM_JOB_ID (restart count $RESTART_COUNT)."\n'
            returnText += '    scontrol requeue "$SLURM_JOB_ID"\n'
            returnText += '}\n'
            returnText += '\n'
            # SIGUSR1 is only ever the walltime warning. Requeue FIRST so that a
            # slow checkpoint can never cost us the restart, then ask the task to
            # stop and give it a bounded window to finish writing its files.
            returnText += 'on_usr1() {\n'
            returnText += '    echo "SIGUSR1 received: walltime warning."\n'
            returnText += '    WALLTIME=1\n'
            returnText += '    requeue_self\n'
            returnText += '    kill -TERM "${PID}" 2>/dev/null\n'
            returnText += '    WAITED=0\n'
            returnText += '    while [ "$WAITED" -lt 25 ] && kill -0 "${PID}" 2>/dev/null; do\n'
            returnText += '        sleep 1\n'
            returnText += '        WAITED=$((WAITED + 1))\n'
            returnText += '    done\n'
            returnText += '    exit 0\n'
            returnText += '}\n'
            returnText += '\n'
            # SIGTERM means one of three things: the walltime kill (already
            # requeued by on_usr1), a preemption kill (SLURM requeues that one
            # itself), or an 'scancel'. An 'scancel' must stop the chain for
            # good and never sends SIGUSR1 first, so requeueing from here would
            # resurrect a job the user had just cancelled.
            returnText += 'on_term() {\n'
            returnText += '    echo "SIGTERM received (walltime warning seen: $WALLTIME); not requeueing from this path."\n'
            returnText += '    kill -TERM "${PID}" 2>/dev/null\n'
            returnText += '    exit 0\n'
            returnText += '}\n'
            returnText += '\n'
            returnText += 'trap on_usr1 SIGUSR1\n'
            returnText += 'trap on_term SIGTERM\n'
            # No trap on SIGCONT. Slurm sends CONT together with the walltime
            # USR1, and a bash that runs a CONT handler inside 'wait' drops the
            # USR1, so the job never requeues (measured on Pax 2026-11-20).
      else:
            # No chain configured: nothing to restart, so just pass the stop on
            # to the child and leave. SIGUSR1 is trapped as a no-op because an
            # untrapped SIGUSR1 would otherwise kill this shell outright 30
            # seconds before the walltime limit.
            returnText += 'trap \'echo "SIGUSR1 received (no chain configured); ignoring."\' SIGUSR1\n'
            returnText += ('trap \'echo "Signal received!"; kill -TERM "${PID}" 2>/dev/null; '
                           'exit 0\' SIGTERM\n')
      returnText += '\n'

      #-------------------------------------------------
      
      # activate modules 
      # returnText += 'module load gcc/11.2.0 \n'
      # returnText += 'module unload gcc/7.3.0 \n'
      # module load singularity only in the OLD-cluster singularity path; the NEW
      # cluster has no singularity module (conda-native), so skip it there.
      if not use_conda:
            returnText += 'module load singularity || exit 1\n'

      # for debugging and diagnostics logging 
      returnText += 'echo "-------------1---------------"\n'
      returnText += 'echo "Job is running on node(s): $SLURM_JOB_NODELIST "\n'
      returnText += 'echo "Job is running on host: $SLURMD_NODENAME "\n'
      returnText += 'echo "Job ID is: $SLURM_JOB_ID"\n'
      returnText += 'echo "Job name is: $SLURM_JOB_NAME"\n'
      returnText += 'echo "-------------2---------------"\n'
      returnText += 'if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi; else echo "nvidia-smi not found (CPU node)"; fi\n'
      returnText += 'echo "-------------3---------------"\n'
      returnText += 'printenv CUDA_VISIBLE_DEVICES\n'
      returnText += 'echo "-------------4---------------"\n'
      returnText += '\n'
      
      # deactivate dispaly
      returnText += 'unset DISPLAY\n'
      returnText += 'export QT_QPA_PLATFORM="offscreen"\n'
      returnText += 'export MPLBACKEND="agg"\n'
      returnText += '\n'

      # Temporary files go to scratch, one folder per job, deleted when the job
      # script exits. /tmp on a compute node is its RAM (hpc skill, order 8).
      # Python's tempfile, used by the task drivers and evaluators, follows TMPDIR.
      # A requeued job keeps its job id, so it gets the same folder. Preemption
      # kills with no grace time, so the EXIT trap never ran for that attempt:
      # clear its leftovers first (that attempt is dead, nothing else uses them).
      returnText += 'export TMPDIR="/cluster/scratch/$USER/tmp/$SLURM_JOB_ID"\n'
      returnText += 'rm -rf -- "$TMPDIR"\n'
      returnText += 'mkdir -p "$TMPDIR"\n'
      returnText += 'trap \'rm -rf -- "$TMPDIR"\' EXIT\n'
      returnText += 'echo "TMPDIR=$TMPDIR"\n'
      # A successor is submitted with 'env -u TMPDIR sbatch' (below and in
      # SubmitJob): with --export=ALL it would inherit this job's TMPDIR, and the
      # node creates that folder when the successor starts, leaving it behind.
      returnText += '\n'

      # # activate conda environment
      # returnText += 'echo "------Conda Env-----" \n'
      # returnText += 'source  /cluster/tufts/levinlab/hhazan01/miniconda3/etc/profile.d/conda.sh \n'
      # returnText += 'eval "$(conda shell.bash hook)" \n'
      # returnText += 'conda activate ' + condaEnv + '\n'
      # returnText += '\n'
      # returnText += 'echo "------Env Exp-----" \n'
      # returnText += 'export LD_LIBRARY_PATH=/cluster/tufts/levinlab/hhazan01/miniconda3/envs/delayW/lib:$LD_LIBRARY_PATH\n'
      # returnText += 'ldd /cluster/tufts/levinlab/hhazan01/miniconda3/envs/delayW/lib/python3.10/site-packages/numpy/_core/_multiarray_umath.cpython-310-x86_64-linux-gnu.so | grep libstdc++'
      # returnText += '\n'
      # returnText += 'echo "------Lib-----" \n'
      # returnText += 'echo $LD_LIBRARY_PATH  \n'
      # returnText += 'echo "-----------" \n'
      
      # job start message + timestamp
      returnText += 'echo "Job started!"\n'
      returnText += 'date\n'
      returnText += 'echo "-----------------------------"\n'

      # Debug SLURM variables before singularity
      returnText += 'echo "------SLURM Env Debug-----"\n'
      returnText += 'echo "SLURM_MEM_PER_CPU=$SLURM_MEM_PER_CPU"\n'
      returnText += 'echo "SLURM_MEM=$SLURM_MEM"\n'
      returnText += 'echo "SLURM_MEM_PER_NODE=$SLURM_MEM_PER_NODE"\n'
      returnText += 'echo "SLURM_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK"\n'
      returnText += 'echo "SLURM_CPUS_ON_NODE=$SLURM_CPUS_ON_NODE"\n'
      returnText += 'echo "SLURM_NTASKS=$SLURM_NTASKS"\n'
      returnText += 'echo "-----------------------------"\n'
      
      # Execution block. Ensure project root is always importable.
      project_root = os.path.dirname(os.path.abspath(__file__))
      nv_flag = '--nv ' if int(jobGPUs) > 0 else ''
      # extra_pythonpath (default '') lets a task inject additional import roots
      # (e.g. a decoupled scorer's repo + vendored cluster libs) without touching
      # the shared default for every other task.
      pythonpath_val = project_root if not extra_pythonpath else f'{project_root}:{extra_pythonpath}'

      if use_conda:
            # NEW-cluster conda-native path. Activate the env and run the command
            # directly (no container). SLURM_* vars are already in this shell's
            # environment (no --env passthrough needed). PYTHONPATH + thread caps
            # are set exactly as the singularity path set them, for parity.
            returnText += 'echo "------Conda Exec-----"\n'
            conda_init_path = conda_sh.removeprefix('source ').strip()
            returnText += f'source {shlex.quote(conda_init_path)} || exit 1\n'
            returnText += f'conda activate {shlex.quote(condaEnv)} || exit 1\n'
            # Some Pax nodes load the system libstdc++ (no CXXABI_1.3.15) before the
            # env's own copy, so compiled imports fail there (hpc skill, cluster.md).
            returnText += 'export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"\n'
            returnText += f'export PYTHONPATH={shlex.quote(pythonpath_val)}\n'
            returnText += 'export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}\n'
            returnText += 'export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}\n'
            returnText += 'export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}\n'
            message = f"Running command in conda env {condaEnv}: {command}"
            returnText += f'echo {shlex.quote(message)}\n'
            returnText += command + ' &\n'

      else:
            # OLD-cluster singularity path (unchanged).
            returnText += 'echo "------Singularity Exec-----"\n'
            # Build env args only for variables that are set to avoid empty --env entries.
            returnText += 'SINGULARITY_ENV_ARGS=""\n'
            returnText += 'for V in SLURM_JOB_ID SLURM_MEM_PER_NODE SLURM_MEM_PER_CPU SLURM_MEM SLURM_CPUS_PER_TASK SLURM_CPUS_ON_NODE SLURM_NTASKS SLURM_JOB_NUM_NODES; do\n'
            returnText += '  if [ -n "${!V:-}" ]; then\n'
            returnText += '    SINGULARITY_ENV_ARGS="$SINGULARITY_ENV_ARGS --env ${V}=${!V}"\n'
            returnText += '  fi\n'
            returnText += 'done\n'

            # Use --cleanenv to avoid host Python/CUDA library leakage into container.
            singularity_cmd = f'singularity exec {nv_flag}--cleanenv --bind /cluster:/cluster ' \
                             f'--env PYTHONPATH={shlex.quote(pythonpath_val)} ' \
                             f'--env OMP_NUM_THREADS=${{SLURM_CPUS_PER_TASK:-1}} ' \
                             f'--env OPENBLAS_NUM_THREADS=${{SLURM_CPUS_PER_TASK:-1}} ' \
                             f'--env MKL_NUM_THREADS=${{SLURM_CPUS_PER_TASK:-1}} ' \
                             f'$SINGULARITY_ENV_ARGS ' \
                             f'{shlex.quote(singularity_image)} {command}'
            message = f"Running command in Singularity: {singularity_cmd}"
            returnText += f'echo {shlex.quote(message)}\n'
            returnText += singularity_cmd + ' &\n'
      returnText += 'PID="$!"\n'
      returnText += 'wait "$PID"\n'
      returnText += '\n'      
      
      # Check exit status
      returnText += 'EXIT_STATUS=$?\n'
      returnText += 'if [ $EXIT_STATUS -eq 0 ]; then\n'
      returnText += '    echo "Python script completed successfully"\n'
      
      # job end message + timestamp
      returnText += '    echo "Job ended!"\n'
      returnText += '    date\n'
      returnText += '    echo "-----------------------------"\n'

      # submit the successor job to slurm (unless the STOP sentinel is present).
      if nextTask and stop_sentinel:
            returnText += '    if [ -f "' + stop_sentinel + '" ]; then\n'
            returnText += '        echo "STOP sentinel present; not resubmitting successor."\n'
            returnText += '    else\n'
            returnText += '        env -u TMPDIR sbatch ' + nextTask + '\n'
            returnText += '    fi\n'
      elif nextTask:
            returnText += '    env -u TMPDIR sbatch ' + nextTask + '\n'
      # returnText += '    rm ' + nextTask + '\n'

      returnText += 'else\n'
      returnText += '    echo "Python script failed with exit status: $EXIT_STATUS"\n'
      returnText += '    exit "$EXIT_STATUS"\n'
      returnText += 'fi\n'
      returnText += '\n'


      # # delete this script
      # returnText += 'rm ' + scriptName + '\n'
      # returnText += '\n'

      return returnText

# Write a job script atomically: unique temp file in the same folder, fsync,
# then os.replace. Two jobs that write the same script path at once (the agent
# and its task share scripts/Agent_idx_N_...sh) used to interleave with plain
# open('w') and leave the tail of the longer script behind, a bash syntax error
# ("unexpected EOF while looking for matching quote", 2026-10-18). With a rename
# the file is always one writer's complete script.
def WriteScriptAtomic(path, text):
      folder = os.path.dirname(os.path.abspath(path))
      tmp = os.path.join(folder, '.' + os.path.basename(path) + '.' + str(os.getpid()) + '.' + os.urandom(4).hex() + '.tmp')
      try:
            with open(tmp, 'w') as file:
                  file.write(text)
                  file.flush()
                  os.fsync(file.fileno())
            os.replace(tmp, path)
      finally:
            if os.path.exists(tmp):
                  os.remove(tmp)

# This function submit a job to the slurm
def SubmitJob(slurmScript, jobName):
      # create a file with the slurm script
      WriteScriptAtomic(jobName, slurmScript)

      # submit the job to the slurm
      # Not the submitting job's TMPDIR: with --export=ALL the new job inherits it,
      # and the node creates that folder at job start, so every child job left an
      # empty folder named after its parent on scratch (Pax test 2026-11-30).
      os.system('env -u TMPDIR sbatch ' + jobName)