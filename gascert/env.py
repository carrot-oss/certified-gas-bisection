"""Provenance: hardware and software versions written next to every result."""
import datetime
import json
import os
import platform
import subprocess
import sys


PINNED_HASHSEED = '0'


def ensure_hashseed(seed=PINNED_HASHSEED):
    """Re-exec the interpreter with PYTHONHASHSEED pinned.

    Qiskit's transpiler iterates hash-ordered containers, so compiled circuits (and the
    Clifford+T counts derived from them) can differ between processes unless the hash seed
    is fixed (observed: n = 5, depth 64002 vs 60036 for the same circuit). Every driver that
    builds circuits calls this first; the published results use PYTHONHASHSEED=0."""
    if os.environ.get('PYTHONHASHSEED') != seed:
        os.environ['PYTHONHASHSEED'] = seed
        os.execv(sys.executable, [sys.executable] + sys.argv)


def _sysctl(key):
    try:
        return subprocess.check_output(['sysctl', '-n', key], text=True).strip()
    except Exception:
        return None


def environment():
    import networkx, numpy, pandas, qiskit, qiskit_aer, scipy
    mem = _sysctl('hw.memsize')
    info = {
        'timestamp': datetime.datetime.now().isoformat(timespec='seconds'),
        'machine': _sysctl('hw.model'),
        'cpu': _sysctl('machdep.cpu.brand_string'),
        'cores_physical': _sysctl('hw.physicalcpu'),
        'cores_performance': _sysctl('hw.perflevel0.physicalcpu'),
        'cores_efficiency': _sysctl('hw.perflevel1.physicalcpu'),
        'ram_gb': round(int(mem) / 2**30, 1) if mem else None,
        'os': platform.platform(),
        'python': sys.version.split()[0], 'pythonhashseed': os.environ.get('PYTHONHASHSEED'),
        'qiskit': qiskit.__version__, 'qiskit_aer': qiskit_aer.__version__,
        'numpy': numpy.__version__, 'scipy': scipy.__version__,
        'networkx': networkx.__version__, 'pandas': pandas.__version__,
    }
    try:
        import pygridsynth
        info['pygridsynth'] = getattr(pygridsynth, '__version__', 'installed')
    except ImportError:
        pass
    return info


def write_environment(result_dir, extra=None):
    os.makedirs(result_dir, exist_ok=True)
    info = environment()
    info['argv'] = sys.argv
    if extra:
        info.update(extra)
    with open(os.path.join(result_dir, 'hardware.json'), 'w') as f:
        json.dump(info, f, indent=2)
    return info
