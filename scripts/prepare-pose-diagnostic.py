"""Create an instrumented copy of the existing hiking_dense.py runner."""
import argparse
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('runner', type=Path)
parser.add_argument('output', type=Path)
args = parser.parse_args()
source = args.runner.read_text()
changes = [
    ('    frame_records = {}', '    frame_records = {}\n    live_records = {}'),
    ('        if mode == Mode.INIT:\n            # Initialize',
     '        if mode == Mode.INIT:\n            live_records[i] = frame.T_WC.data.detach().reshape(-1).clone()\n            # Initialize'),
    ('                relative = reference_pose.inv() * frame.T_WC',
     '                live_records[i] = frame.T_WC.data.detach().reshape(-1).clone()\n                relative = reference_pose.inv() * frame.T_WC'),
    ('        final_keys =', '''        with (save_dir / "live-frame-sim3.txt").open("w") as live:
            for idx, stamp in enumerate(dataset.timestamps[:len(dataset)]):
                pose = live_records.get(idx)
                print(stamp, *(pose.tolist() if pose is not None else [float("nan")] * 8), file=live)
        final_keys ='''),
    ('as stream:\n            for idx, stamp', 'as stream, (save_dir / "corrected-frame-sim3.txt").open("w") as corrected:\n            for idx, stamp'),
    ('values = [float("nan")] * 7', 'values = [float("nan")] * 8'),
    ('final_keys[idx], 0, :7', 'final_keys[idx], 0, :'),
    ('pose.data.reshape(-1)[:7].tolist()', 'pose.data.reshape(-1).tolist()'),
    ('print(stamp, *values, file=stream)', 'print(stamp, *values[:7], file=stream)\n                print(stamp, *values, file=corrected)'),
]
for before, after in changes:
    if source.count(before) != 1:
        raise ValueError(f'Unexpected runner structure at {before!r}')
    source = source.replace(before, after)
compile(source, str(args.output), 'exec')
args.output.write_text(source)
