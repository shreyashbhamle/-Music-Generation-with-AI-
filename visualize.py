
"""visualize.py
Creates a piano-roll-like visualization for a MIDI file and plots note distribution.
"""
import argparse
from music21 import converter
import matplotlib.pyplot as plt
import numpy as np

def piano_roll(midi_path, out_path='pianoroll.png'):
    s = converter.parse(midi_path)
    notes = []
    for el in s.flat.notes:
        start = el.offset
        dur = el.quarterLength
        if el.isNote:
            pitch = el.pitch.midi
            notes.append((start, dur, pitch))
        elif el.isChord:
            for n in el.pitches:
                notes.append((start, dur, n.midi))
    if not notes:
        print('No notes found for', midi_path); return
    starts = [n[0] for n in notes]
    ends = [n[0]+n[1] for n in notes]
    pitches = [n[2] for n in notes]
    fig, ax = plt.subplots(figsize=(12,6))
    for s,e,p in zip(starts, ends, pitches):
        ax.hlines(p, s, e, linewidth=6)
    ax.set_xlabel('Time (quarter length)')
    ax.set_ylabel('MIDI pitch')
    plt.title('Piano-roll visualization')
    plt.savefig(out_path)
    print('Saved', out_path)

def note_distribution(midi_path, out_path='note_dist.png'):
    s = converter.parse(midi_path)
    pitches = []
    for el in s.flat.notes:
        if el.isNote:
            pitches.append(el.pitch.midi)
        elif el.isChord:
            pitches.extend([p.midi for p in el.pitches])
    if not pitches:
        print('No notes found.'); return
    plt.figure(figsize=(10,4))
    plt.hist(pitches, bins=range(min(pitches), max(pitches)+1))
    plt.title('Note distribution (MIDI pitches)')
    plt.xlabel('MIDI pitch')
    plt.ylabel('Count')
    plt.savefig(out_path)
    print('Saved', out_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--midi', required=True)
    parser.add_argument('--pianoroll_out', default='pianoroll.png')
    parser.add_argument('--note_dist_out', default='note_dist.png')
    args = parser.parse_args()
    piano_roll(args.midi, args.pianoroll_out)
    note_distribution(args.midi, args.note_dist_out)
