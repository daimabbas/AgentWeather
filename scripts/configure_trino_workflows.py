"""Insert opt-in Trino steps, preserving current cron, permissions and other edits."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANCHORS = {
    'hourly.yml': '      - name: Ingest, synchronize and run all agents',
    'training.yml': '      - name: Refresh historical data and features',
    'dashboard_snapshot.yml': '      - name: Retrieve last published snapshot if available',
}
ENV = "      AGENTWEATHER_V2_READ_ENGINE: ${{ vars.AGENTWEATHER_V2_READ_ENGINE || 'flight' }}"
INSTALL = """      - name: Install Trino read client
        if: vars.AGENTWEATHER_STORAGE_VERSION == '2' && vars.AGENTWEATHER_V2_READ_ENGINE == 'trino'
        run: python -m pip install --timeout 30 --retries 2 'trino>=0.330,<1'
"""
PROBE = """      - name: Verify Trino AQI read before new writes
        if: github.event_name == 'workflow_dispatch' && vars.AGENTWEATHER_STORAGE_VERSION == '2' && vars.AGENTWEATHER_V2_READ_ENGINE == 'trino'
        timeout-minutes: 4
        run: python -m scripts.probe_trino_read
"""


def patch_workflow(text, name):
    # Fast hourly performs its own secure preflight and uses a cached runtime.
    # Do not reintroduce the legacy installation/preflight steps.
    if name == 'hourly.yml' and 'scripts.run_hourly_fast' in text:
        if ENV not in text:
            raise ValueError('Fast hourly read engine setting is missing; review manually.')
        return text
    anchor = ANCHORS[name]
    if text.count(anchor) != 1:
        raise ValueError(f'{name}: expected step is not unique. No automatic edits.')
    if 'AGENTWEATHER_V2_READ_ENGINE:' not in text:
        lines = text.splitlines(keepends=True)
        indexes = [i for i, line in enumerate(lines) if line.startswith('      AGENTWEATHER_STORAGE_VERSION:')]
        if len(indexes) != 1:
            raise ValueError(f'{name}: expected storage setting is not unique.')
        lines.insert(indexes[0]+1, ENV+'\n')
        text = ''.join(lines)
    elif ENV not in text:
        raise ValueError(f'{name}: read engine configured differently; review manually.')
    if '      - name: Install Trino read client\n' not in text:
        text = text.replace(anchor, INSTALL+anchor, 1)
    if name == 'hourly.yml' and '      - name: Verify Trino AQI read before new writes\n' not in text:
        text = text.replace(anchor, PROBE+anchor, 1)
    return text


def main(root=ROOT):
    # Compute all edits before writing any. Do not replace workflows with old ZIP copies.
    edits = {}
    for name in ANCHORS:
        p = Path(root)/'.github'/'workflows'/name
        old = p.read_text(encoding='utf-8-sig')
        new = patch_workflow(old, name)
        if old != new:
            edits[p] = new
    for p, text in edits.items():
        p.write_text(text, encoding='utf-8')
        print('[PASS] Updated', p.name)
    print('[PASS] Workflow updates ready. Existing schedules preserved.')


if __name__ == '__main__':
    main()
