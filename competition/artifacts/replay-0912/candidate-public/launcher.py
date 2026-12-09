"""Single-attempt jury evaluation on the existing Modal host and volumes."""
import hashlib
import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
import modal

ROOT = pathlib.Path('/tmp/halo-rejeu-candidat-0912')
CLONE = ROOT / 'clone'
REVISION = '099010cd85d33afc1f82e9083002a0d97b12d700'
if modal.is_local():
    os.chdir(CLONE)
    sys.path.insert(0, str(CLONE))
from examples.fiche_prouvee import modal_host as host
app = host.app
replay_image = (modal.Image.from_registry('public.ecr.aws/whitecircle/halo:hopper-1.3.0')
    .entrypoint([])
    .add_local_dir(CLONE, '/workspace', copy=True, ignore=['.git', '**/__pycache__', '.env'])
    .env({'HALO_SUBMISSION_REVISION': REVISION, 'HF_HOME': '/hf-cache',
          'HF_HUB_DISABLE_IMPLICIT_TOKEN': '1', 'PYTHONUNBUFFERED': '1',
          'TOKENIZERS_PARALLELISM': 'false'}))

@app.function(image=replay_image, gpu='H100!', cpu=(4,4), memory=(65536,65536),
              timeout=1500, startup_timeout=60, retries=0, max_containers=1,
              scaledown_window=2,
              volumes={host.OUTPUT_MOUNT:host.outputs, host.HF_CACHE_MOUNT:host.hf_cache})
def replay_eval(arm):
    import yaml
    started = time.monotonic()
    for key in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'HUGGINGFACE_TOKEN'):
        os.environ.pop(key, None)
    os.environ['HF_TOKEN_PATH'] = '/tmp/no-hf-token'
    os.chdir('/workspace')
    destination = pathlib.Path('/outputs/rejeu-candidat-public-0912') / arm
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / 'started.json'
    if marker.exists():
        raise RuntimeError('Arm already started; automatic replay forbidden')
    marker.write_text(json.dumps({'utc':datetime.now(timezone.utc).isoformat()}))
    host.outputs.commit()
    preflight = subprocess.run(['bash','-c','df -h /tmp /hf-cache /outputs; free -h; nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv'],capture_output=True,text=True,check=True).stdout
    print(preflight,flush=True)
    gpu_names = subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip().splitlines()
    if len(gpu_names)!=1 or 'H100' not in gpu_names[0] or 'H200' in gpu_names[0]:
        raise RuntimeError('Exactly one H100 required; evaluation not started')
    if shutil.disk_usage('/tmp').free < 20*1024**3:
        raise RuntimeError('Insufficient scratch space')
    manifest = yaml.safe_load(pathlib.Path('competition/submission.yaml').read_text())
    command = manifest['finetune']['eval_command']
    if arm=='base':
        command = command.replace('Powlisher/qwen3-4b-fiche-prouvee',manifest['extra']['model']).replace(manifest['extra']['checkpoint_revision'],manifest['extra']['base_revision'])
    summary = {'source_commit':REVISION,'date_utc':datetime.now(timezone.utc).isoformat(),
        'command':command,'arm':arm,'image':'public.ecr.aws/whitecircle/halo:hopper-1.3.0',
        'gpu_request':'H100!','gpu_names':gpu_names,'preflight':preflight,'attempt':1,
        'cache':'existing fiche-prouvee-hf-cache; no secret attached; implicit token disabled',
        'eval_script_sha256':hashlib.sha256(pathlib.Path('examples/fiche_prouvee/eval.sh').read_bytes()).hexdigest()}
    log_path=destination/'eval.log'
    with log_path.open('w') as log:
        command_start=time.monotonic()
        process=subprocess.Popen(['bash','-c',command],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            deadline = time.monotonic() + 1400
            while process.poll() is None:
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(command, 1400)
                time.sleep(15)
                for progress in pathlib.Path('/tmp/fiche-prouvee-eval').rglob('progress.json'):
                    print('PROGRESS ' + progress.read_text(), flush=True)
            code = process.returncode
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGKILL)
            process.wait()
            code=124
        summary['command_seconds']=time.monotonic()-command_start
    summary['returncode']=code
    files={'eval.log':log_path.read_text()}
    for path in sorted(pathlib.Path('/tmp/fiche-prouvee-eval').rglob('*.json')):
        files[str(path.relative_to('/tmp/fiche-prouvee-eval'))]=path.read_text()
    summary['function_seconds']=time.monotonic()-started
    files['summary.json']=json.dumps(summary,indent=2)+'\n'
    for name,value in files.items():
        target=destination/name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(value)
    host.outputs.commit()
    print('REPLAY_SUMMARY '+files['summary.json'],flush=True)
    return files

@app.local_entrypoint()
def main(arm: str):
    if arm != 'candidate':
        raise ValueError('Only the candidate is authorized')
    out=ROOT/arm
    out.mkdir(exist_ok=False)
    (out/'app-id.txt').write_text(app.app_id+'\n')
    watchdog=threading.Timer(1600,app.stop)
    watchdog.start()
    try:
        for name,value in replay_eval.remote(arm).items():
            target=out/name
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_text(value)
    finally:
        watchdog.cancel()
