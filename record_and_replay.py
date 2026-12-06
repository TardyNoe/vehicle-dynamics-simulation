"""Record a keyboard drive, then replay its exact CSV in Pygame."""
import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    venv_python = root / 'viz' / '.venv' / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sim-python', default=sys.executable,
                        help='Python executable with PyChrono installed (default: current Python).')
    parser.add_argument('--viewer-python', default=str(venv_python if venv_python.exists() else sys.executable),
                        help='Python executable with Pygame installed (default: .venv if present).')
    args = parser.parse_args()
    recording = root / 'simulator' / 'recordings' / ('drive_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.csv')
    recording.parent.mkdir(exist_ok=True)
    print(f'Recording: {recording}', flush=True)
    sim = subprocess.run([args.sim_python, '-u', str(root / 'simulator' / 'simulation_sol_plat.py'),
                          '--keyboard', '--output', str(recording)])
    if sim.returncode:
        print(f'Simulator exited with status {sim.returncode}. Recording retained at {recording}.', file=sys.stderr)
        return sim.returncode
    check = subprocess.run([args.viewer_python, str(root / 'viz' / 'replay_csv_3d.py'), str(recording), '--check'])
    if check.returncode:
        return check.returncode
    return subprocess.call([args.viewer_python, str(root / 'viz' / 'replay_csv_3d.py'), str(recording), '--loop'])


if __name__ == '__main__':
    raise SystemExit(main())
