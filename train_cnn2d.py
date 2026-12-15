import torch
import torch.nn.functional as F
import torchaudio.transforms as T

from src.preprocess.PCGDataset import PCGDataset
from src.models.cnn2d import LightweightCNN2D


SAMPLE_RATE = 2000
DURATION = 5
NUM_SAMPLES = SAMPLE_RATE * DURATION
EPOCHS = 30

mel_transform = T.MelSpectrogram(
    sample_rate=SAMPLE_RATE,
    n_fft=256,
    hop_length=64,
    n_mels=64
)


def prepare_audio(waveform):
    waveform = waveform[:NUM_SAMPLES]
    # Normalisation z-score : enlève l'effet du volume propre à chaque enregistrement
    waveform = (waveform - waveform.mean()) / (waveform.std() + 1e-8)
    waveform = F.pad(
        waveform,
        (0, max(0, NUM_SAMPLES - waveform.numel()))
    )

    mel = mel_transform(waveform)
    log_mel = torch.log(mel.clamp_min(1e-10))

    return log_mel.unsqueeze(0)


from torch.utils.data import Dataset, DataLoader, Subset


class SpectrogramDataset(Dataset):
    def __init__(self, dataset):
        # Les spectrogrammes sont calculés une seule fois ici, et non à chaque époque :
        # l'entraînement sur 30 époques devient beaucoup plus rapide.
        self.data = []
        for index in range(len(dataset)):
            waveform, label = dataset[index]
            self.data.append((prepare_audio(waveform), label))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]


def split_stratifie(labels, part_validation=0.2, seed=0):
    """Sépare les indices en entraînement / validation en gardant
    la même proportion de Normaux et d'Anormaux dans les deux parties."""
    generateur = torch.Generator().manual_seed(seed)  # partition fixe, indépendante de la seed du modèle
    val_indices = []
    for classe in (0, 1):
        indices = torch.where(labels == classe)[0]
        indices = indices[torch.randperm(len(indices), generator=generateur)]
        val_indices += indices[: int(part_validation * len(indices))].tolist()

    val_set = set(val_indices)
    train_indices = [i for i in range(len(labels)) if i not in val_set]
    return train_indices, sorted(val_indices)


if __name__ == "__main__":
    # Seed fixe : mêmes poids de départ et même ordre des données à chaque exécution
    torch.manual_seed(42)

    from torch.utils.data import ConcatDataset

    root = "classification-of-heart-sound-recordings-the-physionetcomputing-in-cardiology-challenge-2016-1.0.0"

    # Les 6 dossiers sont réunis, puis séparés en 80 % entraînement / 20 % validation
    all_data = [
        PCGDataset(f"{root}/{folder}")
        for folder in ["training-a", "training-b", "training-c", "training-d", "training-e", "training-f"]
    ]
    full_dataset = SpectrogramDataset(ConcatDataset(all_data))

    labels = torch.tensor([label for _, label in full_dataset.data])
    train_indices, val_indices = split_stratifie(labels)

    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)

    print("Entraînement :", len(train_dataset))
    print("Validation :", len(val_dataset))

    # Poids de classes calculé sur l'entraînement seul : nb Normaux / nb Anormaux
    train_labels = labels[train_indices]
    n_normaux = (train_labels == 0).sum().item()
    n_anormaux = (train_labels == 1).sum().item()
    print(f"Normaux : {n_normaux}  Anormaux : {n_anormaux}  Poids Anormal : {n_normaux / n_anormaux:.3f}")

    model = LightweightCNN2D()

    criterion = torch.nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, n_normaux / n_anormaux])
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0

        for x, y in train_loader:
            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)

        print(f"Epoch {epoch + 1}/{EPOCHS} - Train Loss : {total_loss / len(train_dataset):.4f}")

    # Evaluation sur les données de validation
    model.eval()
    tp = tn = fp = fn = 0

    with torch.no_grad():
        for x, y in val_loader:
            outputs = model(x)
            predictions = outputs.argmax(dim=1)

            tp += ((predictions == 1) & (y == 1)).sum().item()
            tn += ((predictions == 0) & (y == 0)).sum().item()
            fp += ((predictions == 1) & (y == 0)).sum().item()
            fn += ((predictions == 0) & (y == 1)).sum().item()

    sensibilite = tp / (tp + fn) if tp + fn else 0
    specificite = tn / (tn + fp) if tn + fp else 0
    macc = (sensibilite + specificite) / 2

    print(f"Sensibilité : {sensibilite:.4f}")
    print(f"Spécificité : {specificite:.4f}")
    print(f"MAcc : {macc:.4f}")
    print(f"TP={tp}, TN={tn}, FP={fp}, FN={fn}")

    # Sauvegarde du modèle entraîné : plus besoin de relancer l'entraînement pour les diagnostics
    torch.save(model.state_dict(), "cnn2d_seed42.pt")
    print("Modèle sauvegardé : cnn2d_seed42.pt")