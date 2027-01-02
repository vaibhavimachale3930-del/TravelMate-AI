
import pandas as pd
import re
from difflib import SequenceMatcher

# Load travel chatbot dataset
df = pd.read_csv("dataset/travel_dataset.csv")

df = df.dropna(subset=["instruction", "response"])

questions = df["instruction"].astype(str).tolist()
answers = df["response"].astype(str).tolist()


# Clean user text
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# Find best matching question
def get_response(user_message):

    user_message = clean_text(user_message)

    best_score = 0
    best_answer = None

    for question, answer in zip(questions, answers):

        question = clean_text(question)

        score = SequenceMatcher(
            None,
            user_message,
            question
        ).ratio()

        if score > best_score:
            best_score = score
            best_answer = answer

    if best_score >= 0.45:
        return best_answer

    return (
        "I'm your TravelMate AI assistant! "
        "Please ask me about travel planning, "
        "destinations, flights, hotels or trip details."
    )


# Test chatbot
if __name__ == "__main__":

    while True:

        user_input = input("You: ")

        if user_input.lower() == "exit":
            break

        print("TravelMate AI:", get_response(user_input))
