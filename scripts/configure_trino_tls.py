"""Add optional Trino TLS configuration to existing workflows, preserving cron.

Do not replace the hourly, snapshot or training workflow with an older copy.
Existing read engine, secrets, custom steps and schedules remain unchanged.
"""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
NAMES=('hourly.yml','training.yml','dashboard_snapshot.yml')
HOST="      HOPSWORKS_TRINO_TLS_HOSTNAME: ${{ vars.HOPSWORKS_TRINO_TLS_HOSTNAME }}"
CA="      HOPSWORKS_TRINO_CA_PEM: ${{ secrets.HOPSWORKS_TRINO_CA_PEM }}"
ENGINE="      AGENTWEATHER_V2_READ_ENGINE: ${{ vars.AGENTWEATHER_V2_READ_ENGINE || 'flight' }}"


def patch_workflow(text):
    lines=text.splitlines(keepends=True)
    anchors=[i for i,l in enumerate(lines) if l.startswith('      HOPSWORKS_HOST:')]
    if len(anchors)!=1:
        raise ValueError('Expected one job-level HOPSWORKS_HOST; no changes made.')
    idx=anchors[0]
    additions=[]
    for key,setting in [('HOPSWORKS_TRINO_TLS_HOSTNAME',HOST),('HOPSWORKS_TRINO_CA_PEM',CA),('AGENTWEATHER_V2_READ_ENGINE',ENGINE)]:
        # Put settings at job scope; an existing step-level CA (fast hourly)
        # can safely override the identical optional repository secret.
        present=[l for l in lines if l.startswith('      '+key+':')]
        if len(present)>1:raise ValueError('Duplicate job setting: '+key)
        if not present:additions.append(setting+'\n')
    lines[idx+1:idx+1]=additions
    return ''.join(lines)


def main(root=ROOT):
    import yaml
    changes={}
    for name in NAMES:
        p=Path(root)/'.github'/'workflows'/name
        old=p.read_text(encoding='utf-8-sig')
        new=patch_workflow(old)
        # Keep the existing fast hourly runtime. Ensure other workflows have
        # the documented Trino dependency even if their older patch was missed.
        if name!='hourly.yml':
            from scripts.configure_trino_workflows import patch_workflow as install_trino
            new=install_trino(new,name)
        yaml.safe_load(new)
        if new!=old:changes[p]=new
    for path,text in changes.items():
        path.write_text(text,encoding='utf-8')
        print('[PASS] '+path.name+' TLS settings configured; schedule preserved.')
    print('[PASS] Secure Trino workflow configuration ready.')

if __name__=='__main__':
    try:main()
    except (OSError,ValueError) as exc:
        print('[FAIL]',str(exc));sys.exit(1)
