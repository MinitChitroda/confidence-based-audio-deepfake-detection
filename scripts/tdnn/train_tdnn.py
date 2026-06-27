import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import pandas as pd
from tqdm import tqdm

from tdnn_model import TDNNFakeDetector
from tdnn_dataset import SceneFakeTDNNDataset

# -------- CONFIG --------
METADATA_PATH = "SceneFake_Metadata.xlsx"
BATCH_SIZE = 32
EPOCHS = 8
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_OUT = "tdnn_fake_detector.pt"
SEED = 42
# ------------------------

torch.manual_seed(SEED)


def main():
    
    df = pd.read_excel(METADATA_PATH)

    # Only use SceneFake/train for training
    train_df = df[df["file_path"].str.contains("SceneFake/train")]

    # Use SceneFake/eval strictly for validation
    val_df = df[df["file_path"].str.contains("SceneFake/eval")]


    train_df.to_excel("tdnn_train_split.xlsx", index=False)
    val_df.to_excel("tdnn_val_split.xlsx", index=False)

    train_dataset = SceneFakeTDNNDataset("tdnn_train_split.xlsx", augment=True)
    val_dataset = SceneFakeTDNNDataset("tdnn_val_split.xlsx", augment=False)

    print("Train size:", len(train_df))
    print("Val size:", len(val_df))


    train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=False
    )

    val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=False
    )


    model = TDNNFakeDetector(n_mels=40).to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    best_val_loss = float("inf")

    for epoch in range(EPOCHS):

        print(f"\n===== Epoch {epoch+1}/{EPOCHS} =====")

        # ---- TRAIN ----
        model.train()
        train_loss = 0

        train_bar = tqdm(train_loader, desc="Training", leave=False)

        for x, y in train_bar:
            x = x.to(DEVICE)
            y = y.to(DEVICE)

            optimizer.zero_grad()

            logits = model(x)
            loss = criterion(logits.view(-1), y.view(-1))


            loss.backward()
            optimizer.step()

            train_loss += loss.item()

            train_bar.set_postfix(loss=loss.item())

        train_loss /= len(train_loader)

        # ---- VALIDATION ----
        model.eval()
        val_loss = 0

        val_bar = tqdm(val_loader, desc="Validation", leave=False)

        with torch.no_grad():
            for x, y in val_bar:
                x = x.to(DEVICE)
                y = y.to(DEVICE)

                logits = model(x)
                loss = criterion(logits.view(-1), y.view(-1))


                val_loss += loss.item()
                val_bar.set_postfix(loss=loss.item())

        val_loss /= len(val_loader)

        print(f"Epoch {epoch+1} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), MODEL_OUT)

    print("Training complete.")


if __name__ == "__main__":
    main()
