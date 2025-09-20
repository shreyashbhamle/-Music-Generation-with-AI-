
"""train.py
Training script: loads sequences.npz, trains LSTM, saves model and loss plot.
"""
import argparse, numpy as np, os
import matplotlib.pyplot as plt
from model import build_model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

def main(args):
    data = np.load(args.sequences, allow_pickle=True)
    X = data['X']
    y = data['y']
    vocab = data['vocab']
    vocab_size = len(vocab)
    seq_len = X.shape[1]

    model = build_model(vocab_size=vocab_size, seq_len=seq_len, embed_dim=64, lstm_units=128)
    print(model.summary())

    ckpt = ModelCheckpoint(args.model_out, save_best_only=True, monitor='loss')
    es = EarlyStopping(monitor='loss', patience=5)
    history = model.fit(X, y, epochs=args.epochs, batch_size=args.batch_size, callbacks=[ckpt, es])

    # plot loss
    plt.figure(figsize=(8,4))
    plt.plot(history.history['loss'], label='loss')
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig('training_loss.png')
    print('Saved training_loss.png and model to', args.model_out)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--sequences', default='sequences.npz')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--model_out', default='model.h5')
    args = parser.parse_args()
    main(args)
