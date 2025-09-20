import os
import tempfile
import numpy as np
import pretty_midi
import streamlit as st
import plotly.express as px
from scipy.io import wavfile

from generate import generate_with_model, generate_simple

# ----------------------------
# Page Config
# ----------------------------
st.set_page_config(page_title="🎵 AI Music Generator", layout="wide")

st.title("🎹 AI Music Generator & Visualizer")
st.write("Upload a seed MIDI file or use default. Generate new music with AI or fallback.")

# ----------------------------
# File Inputs
# ----------------------------
model_path = st.text_input("Model path", "model.h5")
vocab_path = st.text_input("Vocab NPZ path", "data/processed_sequences.npz")

uploaded_file = st.file_uploader("Upload a seed MIDI file", type=["mid", "midi"])
if uploaded_file:
    seed_path = "uploaded_seed.mid"
    with open(seed_path, "wb") as f:
        f.write(uploaded_file.read())
else:
    seed_path = "samples/classical.mid"

output_path = st.text_input("Output MIDI filename", "generated.mid")
length = st.slider("Generated length (notes)", 100, 1000, 300, 50)
seq_len = st.slider("Sequence length", 16, 128, 64, 16)
use_model = st.checkbox("Use trained model (TensorFlow required)", value=True)

# ----------------------------
# Simple Synth for Audio
# ----------------------------
def synthesize_simple_wav(midi_path, wav_out, sr=22050):
    """Very simple sine-wave synth for playback (mono)."""
    pm = pretty_midi.PrettyMIDI(midi_path)
    duration = pm.get_end_time()
    t = np.linspace(0, duration, int(sr * duration), False)
    audio = np.zeros_like(t)

    for inst in pm.instruments:
        for n in inst.notes:
            start_idx = int(n.start * sr)
            end_idx = int(n.end * sr)
            if end_idx <= start_idx:
                continue
            freq = pretty_midi.note_number_to_hz(n.pitch)
            length = end_idx - start_idx
            tt = np.linspace(0, n.end - n.start, length, False)
            tone = 0.1 * np.sin(2 * np.pi * freq * tt) * np.hanning(length)
            audio[start_idx:end_idx] += tone

    # normalize
    maxv = np.max(np.abs(audio)) if np.max(np.abs(audio)) > 0 else 1.0
    audio = audio / maxv
    wavfile.write(wav_out, sr, (audio * 32767).astype(np.int16))

# ----------------------------
# Run Generation
# ----------------------------
if st.button("🎶 Generate Music"):
    st.info("⏳ Generating music... please wait")

    success = False
    if use_model and os.path.exists(model_path):
        try:
            success = generate_with_model(model_path, vocab_path, seed_path, output_path, length, seq_len)
        except Exception as e:
            st.warning(f"⚠️ Model generation failed: {e}")
            success = False

    if not success:
        st.warning("⚠️ Falling back to simple generator.")
        generate_simple(vocab_path, seed_path, output_path, length, seq_len)

    if os.path.exists(output_path):
        st.success(f"✅ Music generated and saved as `{output_path}`")

        # ----------------------------
        # Playback
        # ----------------------------
        wav_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav").name
        try:
            synthesize_simple_wav(output_path, wav_tmp, sr=22050)
            st.audio(wav_tmp, format="audio/wav")
        except Exception as e:
            st.error(f"Playback failed: {e}")

        # ----------------------------
        # Download
        # ----------------------------
        with open(output_path, "rb") as f:
            st.download_button("⬇️ Download MIDI", f, file_name=os.path.basename(output_path))

        # ----------------------------
        # Visualization
        # ----------------------------
        try:
            pm = pretty_midi.PrettyMIDI(output_path)
            pitches = [n.pitch for inst in pm.instruments for n in inst.notes]

            st.subheader("📊 MIDI Analysis")
            st.write(f"🎵 Total Notes: {len(pitches)}")
            st.write(f"🎼 Instruments: {', '.join([inst.name if inst.name else 'Unknown' for inst in pm.instruments])}")

            if pitches:
                col1, col2 = st.columns(2)

                with col1:
                    fig1 = px.histogram(pitches, title="Pitch Distribution")
                    st.plotly_chart(fig1, use_container_width=True)

                with col2:
                    bins = max(pitches) - min(pitches) if max(pitches) > min(pitches) else 10
                    fig2 = px.histogram(pitches, nbins=bins, title="Note Frequency Histogram")
                    st.plotly_chart(fig2, use_container_width=True)
            else:
                st.warning("No notes found in this MIDI file.")

        except Exception as e:
            st.error(f"Visualization failed: {e}")

    else:
        st.error("❌ Generation failed. Check paths and vocab file.")
