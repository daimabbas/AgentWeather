"""Update only hourly.yml, keeping existing cron, permissions and env settings."""
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
# SHAP/plots are training/publication concerns. Keep every inference family.
DROP={'matplotlib','seaborn','shap','pytest','ipykernel','streamlit','plotly'}
REQUIRED={'requests','python-dotenv','pandas','numpy','scikit-learn','statsmodels','tensorflow','keras','hopsworks','langgraph','groq','scipy','joblib','pyarrow','pyyaml','tzdata'}

def runtime_requirements(text):
    lines=[];names=set()
    for line in text.splitlines():
        line=line.strip()
        if not line or line.startswith('#'):continue
        m=re.match(r'([A-Za-z0-9_.-]+)',line)
        if not m or line.startswith('-'):raise ValueError('Unexpected requirements format. Review requirements-ci.txt manually.')
        name=m.group(1).lower().replace('_','-')
        if name in DROP or name=='trino':continue
        lines.append(line);names.add(name)
    missing=REQUIRED-names
    if missing:raise ValueError('Missing inference dependencies: '+', '.join(sorted(missing)))
    return '# Hourly inference runtime, derived from requirements-ci.txt.\n'+'\n'.join(lines)+'\ntrino==0.340.0\n'

STEPS='''    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        id: aw_python
        with:
          python-version: '3.11'
      - name: Restore installed hourly environment
        id: aw_env
        uses: actions/cache@v4
        with:
          path: ${{ runner.temp }}/aw-hourly-venv
          key: aw-hourly-env-v1-${{ runner.os }}-${{ runner.arch }}-${{ steps.aw_python.outputs.python-version }}-${{ hashFiles('requirements-hourly.txt') }}
      - name: Install hourly runtime on cache miss
        if: steps.aw_env.outputs.cache-hit != 'true'
        run: |
          python -m venv "$RUNNER_TEMP/aw-hourly-venv"
          "$RUNNER_TEMP/aw-hourly-venv/bin/python" -m pip install --timeout 30 --retries 2 -r requirements-hourly.txt
      - name: Check runtime and Delta support
        run: |
          "$RUNNER_TEMP/aw-hourly-venv/bin/python" -m pip check
          "$RUNNER_TEMP/aw-hourly-venv/bin/python" -c "import trino, deltalake; print('Runtime ready')"
      - name: Fast hourly collection and all four agents
        env:
          HOPSWORKS_TRINO_CA_PEM: ${{ secrets.HOPSWORKS_TRINO_CA_PEM }}
          AGENTWEATHER_FAST_HOURLY: '1'
          PYTHONUNBUFFERED: '1'
        run: '"$RUNNER_TEMP/aw-hourly-venv/bin/python" -m scripts.run_hourly_fast'
'''

def patch_hourly(text):
    # Prior generated workflow has one job; refuse unknown user-custom steps
    # rather than silently overwriting them. Keep all lines before steps.
    if text.count('    steps:\n') != 1:raise ValueError('hourly.yml structure differs; no edits made.')
    prefix,old=text.split('    steps:\n',1)
    allowed={'actions/checkout@v4','actions/setup-python@v5','actions/cache@v4'}
    for line in old.splitlines():
        if line.startswith('      - uses:') and line.split(':',1)[1].strip() not in allowed:
            raise ValueError('Unknown custom workflow action; review before changing hourly.yml.')
        if line.startswith('      - name:') and line.split(':',1)[1].strip() not in {
            'Install Delta support for V2','Install Trino read client','Verify Trino AQI read before new writes','Ingest, synchronize and run all agents','Restore installed hourly environment','Install hourly runtime on cache miss','Check runtime and Delta support','Fast hourly collection and all four agents'}:
            raise ValueError('Unknown custom workflow step; no edits made.')
        if line.startswith('      - run:') and line.split(':',1)[1].strip() not in {'python -m pip install -r requirements-ci.txt','python -m pip check'}:
            raise ValueError('Unknown custom workflow command; no edits made.')
    if 'AGENTWEATHER_V2_READ_ENGINE:' not in prefix:
        target='      AGENTWEATHER_STORAGE_VERSION:'
        lines=prefix.splitlines(keepends=True)
        idx=[i for i,line in enumerate(lines) if line.startswith(target)]
        if len(idx)!=1:raise ValueError('Storage env setting missing or ambiguous.')
        lines.insert(idx[0]+1,"      AGENTWEATHER_V2_READ_ENGINE: ${{ vars.AGENTWEATHER_V2_READ_ENGINE || 'flight' }}\n")
        prefix=''.join(lines)
    return prefix+STEPS

def main(root=ROOT):
    root=Path(root);p=root/'.github'/'workflows'/'hourly.yml'
    old=p.read_text(encoding='utf-8-sig')
    new=patch_hourly(old)
    req=runtime_requirements((root/'requirements-ci.txt').read_text(encoding='utf-8-sig'))
    import yaml
    yaml.safe_load(new)
    (root/'requirements-hourly.txt').write_text(req,encoding='utf-8')
    p.write_text(new,encoding='utf-8')
    print('[PASS] Hourly workflow optimized; existing cron and env preserved. Training and snapshot workflows unchanged.')

if __name__=='__main__':
    try:main()
    except (ValueError,OSError) as exc:
        print('[FAIL]',str(exc));sys.exit(1)
