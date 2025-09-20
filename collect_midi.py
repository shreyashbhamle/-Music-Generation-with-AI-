
"""collect_midi.py
Small helper to check MIDI files in a directory and copy/normalize them for preprocessing.
"""
import os, argparse
from music21 import converter

def check_midis(data_dir):
    files = [f for f in os.listdir(data_dir) if f.lower().endswith(('.mid','.midi'))]
    print(f"Found {len(files)} MIDI files in {data_dir}")
    for f in files:
        path = os.path.join(data_dir, f)
        try:
            s = converter.parse(path)
            print(f"OK: {f}  |  Duration: {s.duration.quarterLength:.2f} quarterLength")
        except Exception as e:
            print(f"ERROR parsing {f}: {e}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='data', help='Directory with MIDI files')
    args = parser.parse_args()
    check_midis(args.data_dir)
