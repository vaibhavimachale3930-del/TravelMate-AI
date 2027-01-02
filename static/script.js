
let sending = false;

function addMessage(text, type) {
    const chatBox = document.getElementById("chatBox");

    const message = document.createElement("div");
    message.className = type === "user"
        ? "user-message"
        : "bot-message";

    message.style.whiteSpace = "pre-line";
    message.textContent = text;

    chatBox.appendChild(message);

    message.scrollIntoView({
        behavior: "smooth",
        block: "end"
    });
}

async function sendMessage() {
    if (sending) return;

    const input = document.getElementById("message");
    const text = input.value.trim();

    if (!text) return;

    sending = true;

    addMessage(text, "user");
    input.value = "";

    try {
        const response = await fetch("/chat", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                message: text
            })
        });

        if (!response.ok) {
            throw new Error("Server error");
        }

        const data = await response.json();

        addMessage(data.reply, "bot");

    } catch (error) {
        addMessage(
            "Sorry! Something went wrong. Please try again.",
            "bot"
        );
    } finally {
        sending = false;
    }
}

function quickMessage(text) {
    document.getElementById("message").value = text;
    sendMessage();
}

function selectDestination(place) {
    document.getElementById("message").value =
        "Plan a trip to " + place;

    document.getElementById("chatbot").scrollIntoView({
        behavior: "smooth"
    });
}

function exploreDestination() {
    const input = document.getElementById("destination");
    const place = input.value.trim();

    if (!place) {
        alert("Please enter a destination!");
        return;
    }

    document.getElementById("message").value =
        "Plan a trip to " + place;

    document.getElementById("chatbot").scrollIntoView({
        behavior: "smooth"
    });

    sendMessage();
}
