"""
generate.py
Load a trained model and generate new MIDI sequences.
If TensorFlow is unavailable, use a simple probabilistic generator.
"""
import argparse, numpy as np, os
from music21 import stream, note, chord, converter

# ----------------------------
# Vocabulary loader
# ----------------------------
def load_vocab(npz_path):
    data = np.load(npz_path, allow_pickle=True)

    if "vocab" in data:
        vocab = data["vocab"].tolist() if isinstance(data["vocab"], np.ndarray) else list(data["vocab"])
    elif "pitchnames" in data:
        vocab = data["pitchnames"].tolist() if isinstance(data["pitchnames"], np.ndarray) else list(data["pitchnames"])
    else:
        vocab = list(data.get("vocab", []))

    if not vocab:
        vocab = ["C4","D4","E4","F4","G4","A4","B4","REST"]

    stoi = data["stoi"].item() if "stoi" in data else {v:i for i,v in enumerate(vocab)}
    itos = data["itos"].item() if "itos" in data else {i:v for i,v in enumerate(vocab)}

    return vocab, stoi, itos

# ----------------------------
# MIDI <-> Tokens
# ----------------------------
def midi_to_seed_tokens(midi_file, stoi, seq_len):
    try:
        s = converter.parse(midi_file)
    except Exception as e:
        print(f"⚠️ Could not parse {midi_file}: {e}")
        return ["REST"] * seq_len

    tokens = []
    for el in s.flatten().notesAndRests:
        if el.isNote:
            tokens.append(str(el.pitch))
        elif el.isChord:
            tokens.append(".".join(str(n) for n in el.normalOrder))
        elif el.isRest:
            tokens.append("REST")

    # pad or trim
    tokens = (["REST"] * (seq_len - len(tokens)) + tokens)[-seq_len:]
    return tokens

def tokens_to_midi(tokens, out_path):
    stream_out = stream.Stream()
    for t in tokens:
        if t == "REST":
            stream_out.append(note.Rest(quarterLength=0.5))
        elif "." in t:
            try:
                pitches = [int(x) for x in t.split(".")]
                c = chord.Chord(pitches)  # ⚡ fixed: don’t add +60 blindly
            except Exception:
                c = chord.Chord([60])  # fallback C4
            c.quarterLength = 0.5
            stream_out.append(c)
        else:
            try:
                n = note.Note(t)
                n.quarterLength = 0.5
                stream_out.append(n)
            except Exception:
                stream_out.append(note.Rest(quarterLength=0.5))
    stream_out.write("midi", fp=out_path)

# ----------------------------
# Model-based generator
# ----------------------------
def generate_with_model(model_path, vocab_npz, seed, out, length=300, seq_len=64):
    try:
        from tensorflow.keras.models import load_model
    except Exception as e:
        print("❌ TensorFlow not available:", e)
        return False

    try:
        vocab, stoi, itos = load_vocab(vocab_npz)
        model = load_model(model_path)
    except Exception as e:
        print("❌ Model load failed:", e)
        return False

    seed_tokens = midi_to_seed_tokens(seed, stoi, seq_len)
    seed_ints = [stoi.get(t, 0) for t in seed_tokens]
    generated = list(seed_tokens)

    for _ in range(length):
        x = np.array(seed_ints).reshape((1, seq_len))
        preds = model.predict(x, verbose=0)[0]
        preds = preds / np.sum(preds)  # normalize
        idx = np.random.choice(len(preds), p=preds)
        token = itos.get(idx, "REST")
        generated.append(token)
        seed_ints = seed_ints[1:] + [idx]

    tokens_to_midi(generated, out)
    return True

# ----------------------------
# Simple fallback generator
# ----------------------------
def generate_simple(vocab_npz, seed, out, length=300, seq_len=64):
    vocab, _, _ = load_vocab(vocab_npz)
    probs = np.ones(len(vocab)) / len(vocab)

    try:
        seed_tokens = midi_to_seed_tokens(seed, {v:i for i,v in enumerate(vocab)}, seq_len)
    except Exception:
        seed_tokens = ["C4"] * seq_len

    generated = list(seed_tokens)
    for _ in range(length):
        idx = np.random.choice(len(vocab), p=probs)
        generated.append(vocab[idx])

    tokens_to_midi(generated, out)
    return True

# ----------------------------
# Main
# ----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="model.h5")
    parser.add_argument("--vocab_npz", default="data/processed_sequences.npz")
    parser.add_argument("--seed", default="samples/classical.mid")
    parser.add_argument("--out", default="generated.mid")
    parser.add_argument("--length", type=int, default=300)
    parser.add_argument("--seq_len", type=int, default=64)
    args = parser.parse_args()

    used = False
    if os.path.exists(args.model):
        used = generate_with_model(args.model, args.vocab_npz, args.seed, args.out, args.length, args.seq_len)

    if not used:
        print("⚠️ Using simple fallback generator (no TensorFlow required).")
        generate_simple(args.vocab_npz, args.seed, args.out, args.length, args.seq_len)

    print("✅ Saved:", args.out)
