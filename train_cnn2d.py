import time

import torch
import torchaudio.transforms as T
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader, ConcatDataset

from src.preprocess.PCGDataset import PCGDataset
from src.models.cnn2d import LightweightCNN2D


SAMPLE_RATE = 2000
WINDOW_FRAMES = 157      # 157 trames du spectrogramme = 5 secondes de signal
EVAL_HOP_FRAMES = 78     # en évaluation : une fenêtre toutes les 2,5 secondes
EPOCHS = 30

# Log-Mel limité à 25-400 Hz : la bande où se trouvent les bruits du cœur
mel_transform = T.MelSpectrogram(
    sample_rate=SAMPLE_RATE,
    n_fft=256,
    hop_length=64,
    n_mels=32,
    f_min=25.0,
    f_max=400.0
)


def prepare_audio(waveform):
    """Spectrogramme Log-Mel de l'enregistrement COMPLET (et plus seulement des 5 premières secondes)."""
    # Normalisation z-score : enlève l'effet du volume propre à chaque enregistrement
    waveform = (waveform - waveform.mean()) / (waveform.std() + 1e-8)
    mel = mel_transform(waveform)
    log_mel = torch.log(mel.clamp_min(1e-10))
    return log_mel.unsqueeze(0)          # forme : [1, 32, nombre_de_trames]


class SpectrogramDataset(Dataset):
    """Calcule une seule fois le spectrogramme complet de chaque enregistrement."""
    def __init__(self, dataset):
        self.data = []
        for index in range(len(dataset)):
            waveform, label = dataset[index]
            self.data.append((prepare_audio(waveform), label))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]


class RandomWindowDataset(Dataset):
    """Entraînement : à chaque passage, une fenêtre de 5 s tirée au hasard dans l'enregistrement."""
    def __init__(self, spectrograms, indices):
        self.spectrograms = spectrograms
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        spectrogram, label = self.spectrograms[self.indices[k]]
        start = torch.randint(0, spectrogram.shape[-1] - WINDOW_FRAMES + 1, (1,)).item()
        return spectrogram[..., start:start + WINDOW_FRAMES], label


def predict_recording(model, spectrogram):
    """Probabilité « Anormal » d'un enregistrement : moyenne sur toutes ses fenêtres de 5 s."""
    starts = range(0, spectrogram.shape[-1] - WINDOW_FRAMES + 1, EVAL_HOP_FRAMES)
    windows = torch.stack([spectrogram[..., s:s + WINDOW_FRAMES] for s in starts])
    return torch.softmax(model(windows), dim=1)[:, 1].mean().item()


def evaluate(model, spectrograms, indices, name):
    """Calcule Se, Sp et MAcc sur une partie des données (seuil 0,5)."""
    model.eval()
    tp = tn = fp = fn = 0
    with torch.no_grad():
        for i in indices:
            spectrogram, label = spectrograms[i]
            prediction = 1 if predict_recording(model, spectrogram) > 0.5 else 0
            tp += (prediction == 1 and label == 1)
            tn += (prediction == 0 and label == 0)
            fp += (prediction == 1 and label == 0)
            fn += (prediction == 0 and label == 1)

    sensibilite = tp / (tp + fn)
    specificite = tn / (tn + fp)
    macc = (sensibilite + specificite) / 2
    print(f"{name} : Se = {sensibilite:.4f}  Sp = {specificite:.4f}  MAcc = {macc:.4f}  "
          f"(TP={tp}, TN={tn}, FP={fp}, FN={fn})")


if __name__ == "__main__":
    # Seed fixe : mêmes poids de départ et même ordre des données à chaque exécution
    torch.manual_seed(42)

    root = "classification-of-heart-sound-recordings-the-physionetcomputing-in-cardiology-challenge-2016-1.0.0"
    folders = ["training-a", "training-b", "training-c", "training-d", "training-e", "training-f"]
    spectrograms = SpectrogramDataset(ConcatDataset([PCGDataset(f"{root}/{f}") for f in folders]))

    # Même partition que Julien : 70 % entraînement / 15 % validation / 15 % test, stratifiée, random_state=0
    labels = [label for _, label in spectrograms.data]
    all_indices = list(range(len(labels)))
    train_idx, test_idx = train_test_split(all_indices, test_size=0.15, stratify=labels, random_state=0)
    train_idx, val_idx = train_test_split(train_idx, test_size=0.15 / 0.85,
                                          stratify=[labels[i] for i in train_idx], random_state=0)
    train_idx, val_idx, test_idx = sorted(train_idx), sorted(val_idx), sorted(test_idx)
    print(f"Entraînement : {len(train_idx)}  Validation : {len(val_idx)}  Test : {len(test_idx)}")

    train_loader = DataLoader(RandomWindowDataset(spectrograms, train_idx), batch_size=16, shuffle=True, num_workers=0)

    model = LightweightCNN2D()
    print("Paramètres :", sum(p.numel() for p in model.parameters()))

    # Poids de classes calculé sur l'entraînement seul : nb Normaux / nb Anormaux
    n_normaux = sum(1 for i in train_idx if labels[i] == 0)
    n_anormaux = sum(1 for i in train_idx if labels[i] == 1)
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, n_normaux / n_anormaux]))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
        print(f"Epoch {epoch + 1}/{EPOCHS} - Train Loss : {total_loss / len(train_idx):.4f}")

    evaluate(model, spectrograms, val_idx, "Validation")

    start_time = time.perf_counter()
    evaluate(model, spectrograms, test_idx, "Test")
    latence_ms = (time.perf_counter() - start_time) / len(test_idx) * 1000
    print(f"Latence moyenne : {latence_ms:.2f} ms par enregistrement (CPU)")

    # Sauvegarde du modèle entraîné
    torch.save(model.state_dict(), "cnn2d_seed42.pt")
    print("Modèle sauvegardé : cnn2d_seed42.pt")