import pandas as pd
import torch
import torch.nn as nn
import re
import random
import pickle
from collections import Counter
from torch.utils.data import Dataset, DataLoader

# -----------------------------
# Settings
# -----------------------------
DATASET_PATH = "dataset/travel_dataset.csv"
MODEL_PATH = "travelmate_model.pth"
DATA_PATH = "travelmate_data.pkl"

MAX_LENGTH = 40
BATCH_SIZE = 64
EPOCHS = 5
EMBEDDING_SIZE = 64
HIDDEN_SIZE = 128

device = torch.device("cpu")

print("Loading travel dataset...")

df = pd.read_csv(DATASET_PATH)
df = df.dropna(subset=["instruction", "intent", "response"])

df["instruction"] = df["instruction"].astype(str)
df["intent"] = df["intent"].astype(str)
df["response"] = df["response"].astype(str)

print("Dataset rows:", len(df))
print("Unique intents:", df["intent"].nunique())


# -----------------------------
# Text preprocessing
# -----------------------------
def tokenize(text):
    text = text.lower()
    return re.findall(r"\b\w+\b", text)


# -----------------------------
# Create vocabulary
# -----------------------------
counter = Counter()

for text in df["instruction"]:
    counter.update(tokenize(text))

vocab = {"<PAD>": 0, "<UNK>": 1}

for word, count in counter.items():
    if count >= 2:
        vocab[word] = len(vocab)

print("Vocabulary size:", len(vocab))


# -----------------------------
# Encode questions
# -----------------------------
def encode_text(text):
    tokens = tokenize(text)

    ids = [
        vocab.get(word, vocab["<UNK>"])
        for word in tokens
    ]

    ids = ids[:MAX_LENGTH]

    ids += [0] * (MAX_LENGTH - len(ids))

    return ids


# -----------------------------
# Encode intent labels
# -----------------------------
intent_names = sorted(df["intent"].unique())

intent_to_id = {
    intent: i
    for i, intent in enumerate(intent_names)
}

id_to_intent = {
    i: intent
    for intent, i in intent_to_id.items()
}


# -----------------------------
# Dataset class
# -----------------------------
class TravelDataset(Dataset):

    def __init__(self, dataframe):
        self.questions = [
            encode_text(text)
            for text in dataframe["instruction"]
        ]

        self.labels = [
            intent_to_id[intent]
            for intent in dataframe["intent"]
        ]

    def __len__(self):
        return len(self.questions)

    def __getitem__(self, index):
        return (
            torch.tensor(self.questions[index]),
            torch.tensor(self.labels[index])
        )


# -----------------------------
# LSTM Model
# -----------------------------
class TravelLSTM(nn.Module):

    def __init__(self, vocab_size, num_classes):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            EMBEDDING_SIZE,
            padding_idx=0
        )

        self.lstm = nn.LSTM(
            EMBEDDING_SIZE,
            HIDDEN_SIZE,
            batch_first=True
        )

        self.dropout = nn.Dropout(0.3)

        self.fc = nn.Linear(
            HIDDEN_SIZE,
            num_classes
        )

    def forward(self, x):
        embedded = self.embedding(x)

        output, (hidden, cell) = self.lstm(embedded)

        final_hidden = hidden[-1]

        final_hidden = self.dropout(final_hidden)

        return self.fc(final_hidden)


# -----------------------------
# Prepare data
# -----------------------------
dataset = TravelDataset(df)

indices = list(range(len(dataset)))
random.seed(42)
random.shuffle(indices)

split = int(len(indices) * 0.8)

train_indices = indices[:split]
test_indices = indices[split:]

train_data = torch.utils.data.Subset(
    dataset,
    train_indices
)

test_data = torch.utils.data.Subset(
    dataset,
    test_indices
)

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE
)


# -----------------------------
# Initialize model
# -----------------------------
model = TravelLSTM(
    len(vocab),
    len(intent_names)
).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# -----------------------------
# Train model
# -----------------------------
print("\nStarting TravelMate AI training...")

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for questions, labels in train_loader:

        questions = questions.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(questions)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    accuracy = 100 * correct / total

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Loss: {total_loss:.4f} | "
        f"Training Accuracy: {accuracy:.2f}%"
    )


# -----------------------------
# Test model
# -----------------------------
model.eval()

correct = 0
total = 0

with torch.no_grad():

    for questions, labels in test_loader:

        outputs = model(questions)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

test_accuracy = 100 * correct / total

print("\nTest Accuracy:", round(test_accuracy, 2), "%")


# -----------------------------
# Save model and data
# -----------------------------
torch.save(model.state_dict(), MODEL_PATH)

responses = {}

for intent, group in df.groupby("intent"):

    responses[intent] = (
        group["response"]
        .drop_duplicates()
        .tolist()
    )

with open(DATA_PATH, "wb") as file:

    pickle.dump(
        {
            "vocab": vocab,
            "intent_names": intent_names,
            "responses": responses
        },
        file
    )

print("\nModel saved successfully!")
print("Model file:", MODEL_PATH)
print("Data file:", DATA_PATH)
