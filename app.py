
import os
import re
import pickle
import torch
import webbrowser
from dotenv import load_dotenv
from rag_engine import search_travel_info
from threading import Timer
from torch import nn

from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    session,
    redirect,
    url_for
)

from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from dotenv import load_dotenv


# ========================================
# FLASK CONFIGURATION
# ========================================

load_dotenv()

app = Flask(__name__)

app.secret_key = os.getenv(
    "FLASK_SECRET_KEY",
    "travelmate_local_secret"
)

app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///travelmate.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)


# ========================================
# DATABASE USER MODEL
# ========================================

class User(db.Model):

    id = db.Column(db.Integer, primary_key=True)

    username = db.Column(
        db.String(100),
        unique=True,
        nullable=False
    )

    email = db.Column(
        db.String(150),
        unique=True,
        nullable=False
    )

    password = db.Column(
        db.String(256),
        nullable=False
    )


# ========================================
# PYTORCH MODEL CONFIGURATION
# ========================================

MODEL_PATH = "travelmate_best_model.pth"
DATA_PATH = "travelmate_model_data.pkl"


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


# ========================================
# LOAD TRAINED MODEL
# ========================================

model = None
vocab = {}
id_to_label = {}


def load_model():

    global model, vocab, id_to_label

    try:

        with open(DATA_PATH, "rb") as file:

            data = pickle.load(file)

        vocab = data["vocab"]
        id_to_label = data["id_to_label"]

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

        print("TravelMate PyTorch model loaded successfully!")

    except Exception as error:

        model = None

        print("Model loading error:", error)


load_model()


# ========================================
# TOKENIZATION
# ========================================

def tokenize(text):

    return re.findall(
        r"[a-z]+|[0-9]+",
        text.lower()
    )


# ========================================
# INTENT PREDICTION
# ========================================

def predict_intent(question):

    if model is None:

        return "unknown", 0.0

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

        output = model(tokens, offsets)

        probabilities = torch.softmax(
            output,
            dim=1
        )

        confidence, predicted = torch.max(
            probabilities,
            dim=1
        )

    intent = id_to_label[predicted.item()]

    confidence_score = confidence.item() * 100

    return intent, confidence_score


# ========================================
# DESTINATION DETECTION
# ========================================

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

    text = question.lower()

    for key, destination in DESTINATIONS.items():

        pattern = r"\b" + re.escape(key) + r"\b"

        if re.search(pattern, text):

            return destination

    return None


# ========================================
# TRAVEL KNOWLEDGE BASE
# ========================================

DESTINATION_INFO = {

    "Manali": {
        "places": [
            "Solang Valley",
            "Hadimba Temple",
            "Mall Road",
            "Atal Tunnel"
        ],
        "budget": 10000,
        "days": 3
    },

    "Goa": {
        "places": [
            "Baga Beach",
            "Calangute Beach",
            "Fort Aguada",
            "Anjuna Beach"
        ],
        "budget": 8000,
        "days": 3
    },

    "Kerala": {
        "places": [
            "Munnar",
            "Alleppey Backwaters",
            "Kochi",
            "Thekkady"
        ],
        "budget": 12000,
        "days": 4
    },

    "Jaipur": {
        "places": [
            "Hawa Mahal",
            "Amber Fort",
            "City Palace",
            "Jantar Mantar"
        ],
        "budget": 7000,
        "days": 3
    },

    "Mumbai": {
        "places": [
            "Gateway of India",
            "Marine Drive",
            "Juhu Beach",
            "Siddhivinayak Temple"
        ],
        "budget": 5000,
        "days": 2
    },

    "Pune": {
        "places": [
            "Shaniwar Wada",
            "Sinhagad Fort",
            "Aga Khan Palace"
        ],
        "budget": 4000,
        "days": 2
    },

    "Shimla": {
        "places": [
            "Mall Road",
            "Kufri",
            "The Ridge",
            "Jakhoo Temple"
        ],
        "budget": 9000,
        "days": 3
    },

    "Delhi": {
        "places": [
            "Red Fort",
            "India Gate",
            "Qutub Minar",
            "Lotus Temple"
        ],
        "budget": 6000,
        "days": 3
    },

    "Rajasthan": {
        "places": [
            "Jaipur",
            "Udaipur",
            "Jodhpur",
            "Jaisalmer"
        ],
        "budget": 15000,
        "days": 5
    }
    

}
#..............

def calculate_budget_breakdown(total_budget):

    hotel = total_budget * 40 // 100
    food = total_budget * 20 // 100
    transport = total_budget * 20 // 100
    activities = total_budget * 15 // 100

    miscellaneous = (
        total_budget
        - hotel
        - food
        - transport
        - activities
    )

    return (
        f"Hotel / Accommodation: Rs. {hotel}\n"
        f"Food: Rs. {food}\n"
        f"Transport: Rs. {transport}\n"
        f"Activities: Rs. {activities}\n"
        f"Miscellaneous: Rs. {miscellaneous}\n"
        f"-----------------------------\n"
        f"Total Budget: Rs. {total_budget}"
    )

# ========================================
# RESPONSE GENERATOR
# ========================================

def generate_response(question):

    text = question.lower().strip()

    destination = detect_destination(question)

    # SAVE LAST DESTINATION

    if destination:

        session["last_destination"] = destination

    else:

        destination = session.get("last_destination")

    info = DESTINATION_INFO.get(destination)

      # GREETING

    if text in [
        "hello",
        "hi",
        "hey",
        "hello there",
        "hi there",
        "hey there"
    ]:

        return (
            "Hello! Welcome to TravelMate AI!\n\n"
            "Where would you like to travel?"
        )
    # DESTINATION REQUEST

    if any(word in text for word in [
        "destination", "where should i go",
        "suggest a place", "travel destination"
    ]):

        return (
            "Here are some popular destinations:\n\n"
            "- Goa\n"
            "- Manali\n"
            "- Kerala\n"
            "- Jaipur\n"
            "- Mumbai\n"
            "- Shimla\n\n"
            "Which destination would you like to explore?"
        )

    # PLACES

    if any(word in text for word in [
        "place", "places", "visit",
        "sightseeing", "attraction",
        "tourist", "explore"
    ]):

        if info:

            places = info["places"]

            return (
                f"Top places to visit in {destination}:\n\n"
                + "\n".join(
                    f"- {place}"
                    for place in places
                )
            )

        session["pending_action"] = "places"

        return "Which destination do you want to explore?"

    # BUDGET
    # BUDGET PLANNER

    if any(word in text for word in [
        "budget", "cost", "expense",
        "expenses", "cheap", "affordable",
        "price", "money", "spend"
    ]):

        if info:

            amount = info["budget"]
            days = info["days"]

            breakdown = calculate_budget_breakdown(amount)

            return (
                f"Travel Budget Planner - {destination}\n\n"
                f"Duration: {days} days\n"
                f"Estimated expenses:\n\n"
                f"{breakdown}\n\n"
                "Note: These are approximate estimates per person. "
                "Actual expenses may vary."
            )

        session["pending_action"] = "budget"

        return "Which destination's budget would you like to calculate?"
    # HOTEL

    if any(word in text for word in [
        "hotel", "hotels", "stay",
        "accommodation", "resort", "room"
    ]):

        if destination:

            return (
                f"For your {destination} trip, you can look for "
                "budget hotels, hostels or homestays near tourist areas.\n\n"
                "Hotel prices vary by date and location. "
                "Live hotel listings are not connected yet."
            )

        session["pending_action"] = "hotel"

        return "Which destination do you need hotels or accommodation for?"



        # PACKING ASSISTANT

    packing_keywords = [
        "pack",
        "packing",
        "luggage",
        "suitcase",
        "what should i carry",
        "what to carry",
        "what to bring",
        "things to carry",
        "things to pack",
        "items to pack",
        "packing list",
        "travel essentials",
        "travel checklist",
        "what do i need to take"
    ]

    if any(keyword in text for keyword in packing_keywords):

        return (
            "Travel Packing Checklist:\n\n"
            "- Clothes according to weather\n"
            "- Comfortable shoes\n"
            "- ID proof and travel tickets\n"
            "- Mobile phone and charger\n"
            "- Medicines and first-aid kit\n"
            "- Toiletries\n"
            "- Water bottle\n"
            "- Sunscreen and sunglasses\n"
            "- Extra clothes\n\n"
            "Pack according to your destination and trip duration!"
        )
    # TRIP PLANNING

    if any(word in text for word in [
        "plan", "trip", "itinerary",
        "travel", "go to", "want to go",
        "going to", "tour", "holiday",
        "vacation", "make itinerary"
    ]):

        if info:

            places = info["places"]
            days = info["days"]
            budget = info["budget"]

            response = (
                f"Your {days}-day {destination} trip plan:\n\n"
            )

            for day in range(days):

                first_place = places[
                    (day * 2) % len(places)
                ]

                second_place = places[
                    (day * 2 + 1) % len(places)
                ]

                response += (
                    f"Day {day + 1}: Visit {first_place} "
                    f"and {second_place}\n"
                )

            response += (
                f"\nEstimated budget: Rs. {budget} per person\n\n"
                "This is a suggested itinerary. "
                "Tell me your starting city and travel dates "
                "for a more suitable plan."
            )

            return response

        session["pending_action"] = "trip"

        return (
            "Where would you like to travel?\n\n"
            "You can choose Goa, Manali, Kerala, Jaipur or Mumbai."
        )

    # ROUTE AND TRANSPORT

    if any(word in text for word in [
        "route", "transport", "train",
        "bus", "flight", "how to reach",
        "how can i reach", "distance"
    ]):

        if destination:

            return (
                f"To plan your route to {destination}, "
                "please tell me your starting city.\n\n"
                "Live train, bus and flight availability "
                "is not connected yet."
            )

        session["pending_action"] = "route"

        return "Please tell me your destination and starting city."

    # BAGGAGE FAQ

    if any(word in text for word in [
        "baggage", "luggage", "suitcase"
    ]):

        return (
            "Baggage allowance depends on your airline "
            "and ticket type.\n\n"
            "Tell me your airline and whether your flight "
            "is domestic or international."
        )

    # DESTINATION ONLY / FOLLOW-UP

    pending_action = session.get("pending_action")

    if destination and info and pending_action:

        session.pop("pending_action", None)

        if pending_action == "places":

            return (
                f"Top places to visit in {destination}:\n\n"
                + "\n".join(
                    f"- {place}"
                    for place in info["places"]
                )
            )

        if pending_action == "budget":

            return (
                f"Estimated budget for {destination}:\n\n"
                f"Duration: {info['days']} days\n"
                f"Approximate cost: Rs. {info['budget']} per person\n\n"
                "This is a rough estimate, not a live price."
            )

        if pending_action == "trip":

            places = info["places"]
            days = info["days"]

            response = f"Your {days}-day {destination} trip plan:\n\n"

            for day in range(days):

                first_place = places[(day * 2) % len(places)]
                second_place = places[(day * 2 + 1) % len(places)]

                response += (
                    f"Day {day + 1}: Visit {first_place} "
                    f"and {second_place}\n"
                )

            response += (
                f"\nEstimated budget: Rs. {info['budget']} per person"
            )

            return response

        if pending_action == "hotel":

            return (
                f"For {destination}, look for budget hotels, "
                "hostels or homestays near tourist areas.\n\n"
                "Live hotel availability is not connected yet."
            )
            # PACKING ASSISTANT

    if any(word in text for word in [
        "pack", "packing", "luggage",
        "what should i carry", "essentials"
    ]):

        return (
            "Travel Packing Checklist:\n\n"
            "- Clothes according to weather\n"
            "- Comfortable shoes\n"
            "- ID proof and travel tickets\n"
            "- Mobile phone and charger\n"
            "- Medicines and first-aid kit\n"
            "- Toiletries\n"
            "- Water bottle\n"
            "- Sunscreen and sunglasses\n\n"
            "Pack according to your destination and trip duration!"
        )

    # RAG - RETRIEVE TRAVEL INFORMATION

    try:

        results = search_travel_info(question)

        if results:

            return (
                "Here is some useful travel information:\n\n"
                + "\n".join(
                    f"- {result}"
                    for result in results
                )
            )

    except Exception as error:

        print("RAG Error:", error)

    return (
        "Sorry, I don't have enough information about that yet. "
        "Try asking about destinations, places, budget or travel plans."
    )

    # RAG - RETRIEVE TRAVEL INFORMATION

    try:

        results = search_travel_info(question)

        if results:

            return (
                "Here is some useful travel information:\n\n"
                + "\n".join(
                    f"- {result}"
                    for result in results
                )
            )

    except Exception as error:

        print("RAG Error:", error)

    return (
        "Sorry, I don't have enough information about that yet. "
        "Try asking about destinations, places, budget or travel plans."
    )

    
    

# ========================================
# REGISTRATION
# ========================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        username = request.form.get(
            "username", ""
        ).strip()

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get(
            "password", ""
        )

        if not username or not email or not password:

            return render_template(
                "register.html",
                message="All fields are required!"
            )

        if User.query.filter_by(username=username).first():

            return render_template(
                "register.html",
                message="Username already exists!"
            )

        if User.query.filter_by(email=email).first():

            return render_template(
                "register.html",
                message="Email already registered!"
            )

        new_user = User(
            username=username,
            email=email,
            password=generate_password_hash(password)
        )

        db.session.add(new_user)
        db.session.commit()

        return render_template(
            "login.html",
            message="Registration successful! You can now login."
        )

    return render_template("register.html")


# ========================================
# LOGIN
# ========================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get(
            "password", ""
        )

        user = User.query.filter_by(
            email=email
        ).first()

        if user and check_password_hash(
            user.password,
            password
        ):

            session.clear()

            session["user_id"] = user.id
            session["username"] = user.username

            return redirect(url_for("home"))

        return render_template(
            "login.html",
            message="Invalid email or password!"
        )

    return render_template("login.html")


# ========================================
# LOGOUT
# ========================================

@app.route("/logout")
def logout():

    session.clear()

    return redirect(url_for("login"))


# ========================================
# HOME
# ========================================

@app.route("/")
def home():

    if "user_id" not in session:

        return redirect(url_for("login"))

    return render_template(
        "index.html",
        username=session.get("username")
    )


# ========================================
# CHAT API
# ========================================

@app.route("/chat", methods=["POST"])
def chat():

    if "user_id" not in session:

        return jsonify({
            "reply": "Please login to use TravelMate AI."
        }), 401

    try:

        data = request.get_json(silent=True) or {}

        user_message = data.get(
            "message", ""
        ).strip()

        if not user_message:

            return jsonify({
                "reply": "Please enter a message."
            }), 400

        if len(user_message) > 5000:

            return jsonify({
                "reply": "Your message is too long."
            }), 400

        intent, confidence = predict_intent(user_message)

        destination = detect_destination(user_message)

        ai_reply = generate_response(user_message)

        return jsonify({
            "reply": ai_reply,
            "intent": intent,
            "confidence": round(confidence, 2),
            "destination": destination or session.get("last_destination")
        })

    except Exception as error:

        print("Chat Error:", str(error))

        return jsonify({
            "reply": "Sorry! Something went wrong. Please try again."
        }), 500


# ========================================
# CLEAR CHAT
# ========================================

@app.route("/clear-chat", methods=["POST"])
def clear_chat():

    if "user_id" not in session:

        return jsonify({
            "reply": "Please login first."
        }), 401

    session.pop("last_destination", None)
    session.pop("pending_action", None)

    return jsonify({
        "reply": "Chat cleared successfully."
    })


# ========================================
# CREATE DATABASE
# ========================================

with app.app_context():

    db.create_all()

    print("TravelMate database and tables created!")


# ========================================
# START APPLICATION
# ========================================

if __name__ == "__main__":

    print("Starting TravelMate AI...")
    print("Opening browser automatically...")

    Timer(
        1.5,
        lambda: webbrowser.open_new(
            "http://127.0.0.1:5000/login"
        )
    ).start()

    app.run(
        debug=True,
        use_reloader=False
    )
