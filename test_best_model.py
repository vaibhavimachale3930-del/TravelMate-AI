
import torch
import pickle
import re
from torch import nn

# --------------------------------
# LOAD SAVED MODEL DATA
# --------------------------------

MODEL_PATH = "travelmate_best_model.pth"
DATA_PATH = "travelmate_model_data.pkl"

with open(DATA_PATH, "rb") as file:
    data = pickle.load(file)

vocab = data["vocab"]
id_to_label = data["id_to_label"]

print("Vocabulary loaded:", len(vocab))
print("Intents loaded:", len(id_to_label))


# --------------------------------
# MODEL ARCHITECTURE
# --------------------------------

class TravelMateModel(nn.Module):

    def __init__(self, vocab_size, num_classes):
        super().__init__()

        self.embedding = nn.EmbeddingBag(
            vocab_size,
            128,
            mode="mean"
        )

        self.network = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, tokens, offsets):

        embeddings = self.embedding(tokens, offsets)

        return self.network(embeddings)


# --------------------------------
# LOAD TRAINED WEIGHTS
# --------------------------------

model = TravelMateModel(
    len(vocab),
    len(id_to_label)
)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

print("TravelMate AI Model Loaded Successfully!")


# --------------------------------
# TEXT PREPROCESSING
# --------------------------------

def tokenize(text):

    text = text.lower()

    words = re.findall(
        r"[a-z]+|[0-9]+",
        text
    )

    return words


# --------------------------------
# INTENT PREDICTION
# --------------------------------

def predict_intent(question):

    words = tokenize(question)

    ids = [
        vocab.get(word, 1)
        for word in words
    ]

    if not ids:
        ids = [1]

    tokens = torch.tensor(
        ids,
        dtype=torch.long
    )

    offsets = torch.tensor(
        [0],
        dtype=torch.long
    )

    with torch.no_grad():

        output = model(
            tokens,
            offsets
        )

        probabilities = torch.softmax(
            output,
            dim=1
        )

        confidence, predicted = torch.max(
            probabilities,
            dim=1
        )

    intent = id_to_label[
        predicted.item()
    ]

    confidence_score = confidence.item() * 100

    return intent, confidence_score


# --------------------------------
# DESTINATION DETECTION
# --------------------------------

DESTINATIONS = {
    "goa": "Goa",
    "manali": "Manali",
    "kerala": "Kerala",
    "jaipur": "Jaipur",
    "mumbai": "Mumbai",
    "pune": "Pune",
    "shimla": "Shimla",
    "delhi": "Delhi",
    "rajasthan": "Rajasthan",
    "rajsthan": "Rajasthan",
    "udaipur": "Udaipur",
    "jodhpur": "Jodhpur",
    "agra": "Agra",
    "ooty": "Ooty",
    "lonavala": "Lonavala",
    "mahabaleshwar": "Mahabaleshwar",
    "nashik": "Nashik",
    "kolhapur": "Kolhapur",
    "sangli": "Sangli",
    "hyderabad": "Hyderabad",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "chennai": "Chennai",
    "andaman": "Andaman",
    "kashmir": "Kashmir",
    "sikkim": "Sikkim",
    "darjeeling": "Darjeeling"
}


def detect_destination(question):

    question = question.lower()

    for key, destination in DESTINATIONS.items():

        if key in question:
            return destination

    return None


# --------------------------------
# TRAVELMATE AI TEST CHATBOT
# --------------------------------

print("\n================================")
print("       TRAVELMATE AI")
print("================================")

print("Ask me travel-related questions!")
print("Type 'exit' to stop.\n")


while True:

    question = input("You: ").strip()

    if question.lower() == "exit":
        print("TravelMate AI: Happy Journey! Goodbye!")
        break

    if not question:
        print("Please enter a question.")
        continue

    # Predict intent
    intent, confidence = predict_intent(question)

    # Detect destination
    destination = detect_destination(question)

    # Display results
    print("\nTravelMate AI Results")

    print("Intent:", intent)

    print(
        f"Confidence: {confidence:.2f}%"
    )

    if destination:

        print(
            "Detected Destination:",
            destination
        )

    else:

        print(
            "Detected Destination: Not Found"
        )

    print("-" * 40)
