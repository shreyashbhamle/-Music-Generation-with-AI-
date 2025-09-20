import os
import argparse
import numpy as np
from music21 import converter, instrument, note, chord

def get_notes_from_midi(midi_path):
    midi = converter.parse(midi_path)
    notes = []
    try:
        parts = instrument.partitionByInstrument(midi)
        if parts:  # file has instrument parts
            for part in parts.parts:
                for element in part.recurse():
                    if isinstance(element, note.Note):
                        notes.append(str(element.pitch))
                    elif isinstance(element, chord.Chord):
                        notes.append('.'.join(str(n) for n in element.normalOrder))
        else:  # file has flat structure
            for element in midi.flat.notes:
                if isinstance(element, note.Note):
                    notes.append(str(element.pitch))
                elif isinstance(element, chord.Chord):
                    notes.append('.'.join(str(n) for n in element.normalOrder))
    except Exception as e:
        print(f"⚠️ Error parsing {midi_path}: {e}")
    return notes

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data", help="Directory with MIDI files")
    parser.add_argument("--output_file", default="data/processed_sequences.npz", help="Output file")
    args = parser.parse_args()

    # Ensure output directory exists
    out_dir = os.path.dirname(args.output_file)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir)

    # Auto fallback to samples if data/ missing or empty
    data_dir = args.data_dir
    if not os.path.exists(data_dir) or len(os.listdir(data_dir)) == 0:
        print("⚠️ No MIDI files found in 'data/'. Falling back to 'samples/'...")
        data_dir = "samples"

    notes = []
    for fn in os.listdir(data_dir):
        if fn.endswith(".mid"):
            file_path = os.path.join(data_dir, fn)
            print(f"Processing {file_path}")
            notes.extend(get_notes_from_midi(file_path))

    # unique notes
    pitchnames = sorted(set(notes))
    note_to_int = {note: num for num, note in enumerate(pitchnames)}

    sequence_length = 50
    network_input = []
    network_output = []

    for i in range(len(notes) - sequence_length):
        seq_in = notes[i:i + sequence_length]
        seq_out = notes[i + sequence_length]
        network_input.append([note_to_int[ch] for ch in seq_in])
        network_output.append(note_to_int[seq_out])

    np.savez(args.output_file,
             network_input=network_input,
             network_output=network_output,
             pitchnames=pitchnames)

    print(f"✅ Saved processed sequences to {args.output_file}")
