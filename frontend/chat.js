const startBtn = document.getElementById("startBtn");
const statusEl = document.getElementById("status");
const chatWindow = document.getElementById("chatWindow");
const messagesEl = document.getElementById("messages");
const messageForm = document.getElementById("messageForm");
const userInput = document.getElementById("userInput");
const endBtn = document.getElementById("endBtn");

const API_PREFIX = "/v1";
let sessionId = null;

const resetMessages = () => {
  messagesEl.innerHTML = "";
};

const toggleEndButton = (visible) => {
  if (!endBtn) return;
  endBtn.classList.toggle("hidden", !visible);
};

const resetSessionState = () => {
  sessionId = null;
  chatWindow.classList.add("hidden");
  toggleEndButton(false);
};

const endChat = async () => {
  if (!sessionId) return;
  statusEl.textContent = "Ending chat…";
  try {
    await fetch(`${API_PREFIX}/sessions/${sessionId}`, {
      method: "DELETE",
    });
  } catch (error) {
    console.warn("Failed to close session:", error);
  } finally {
    resetMessages();
    resetSessionState();
    statusEl.textContent = 'Chat ended. Click "Start chat" to begin a new flow.';
  }
};

const appendMessage = (role, text) => {
  if (!text) return;
  const bubble = document.createElement("div");
  bubble.className = `message ${role}`;
  bubble.textContent = text;
  messagesEl.appendChild(bubble);
  messagesEl.scrollTop = messagesEl.scrollHeight;
};

const renderEvents = (events) => {
  (events || []).forEach((event) => {
    if (event?.type === "message" && event.content) {
      appendMessage("agent", event.content);
    }
  });
};

const handleResponse = async (response) => {
  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || "Request failed");
  }
  return response.json();
};

const startChat = async () => {
  startBtn.disabled = true;
  statusEl.textContent = "Booting agents…";
  resetMessages();
  resetSessionState();
  try {
    const response = await fetch(`${API_PREFIX}/sessions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    const data = await handleResponse(response);
    sessionId = data.session_id;
    chatWindow.classList.remove("hidden");
    if (data.events) {
      renderEvents(data.events);
    }
    statusEl.textContent = `Chat live · session ${sessionId.slice(0, 8)}`;
    toggleEndButton(true);
    userInput?.focus();
  } catch (error) {
    statusEl.textContent = `Failed to start chat: ${error.message}`;
  } finally {
    startBtn.disabled = false;
  }
};

const sendUserMessage = async (message) => {
  const payload = {
    model: "cartesia-line",
    session_id: sessionId,
    messages: [{ role: "user", content: message }],
  };
  const response = await fetch(`${API_PREFIX}/chat/completions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await handleResponse(response);
  const events = data.events || [];
  renderEvents(events);
  const assistant = data.choices?.[0]?.message?.content;
  if (assistant && !events.some((ev) => ev?.type === "message")) {
    appendMessage("agent", assistant);
  }
};

startBtn.addEventListener("click", (event) => {
  event.preventDefault();
  startChat();
});

messageForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!sessionId) {
    statusEl.textContent = "Start a session before sending a message.";
    return;
  }
  const text = userInput.value.trim();
  if (!text) {
    return;
  }
  appendMessage("user", text);
  userInput.value = "";
  statusEl.textContent = "Waiting for the agents...";
  messageForm.querySelector("button")?.setAttribute("disabled", "true");
  try {
    await sendUserMessage(text);
    statusEl.textContent = `Session ${sessionId.slice(0, 8)} · waiting`;
  } catch (error) {
    statusEl.textContent = `Error: ${error.message}`;
  } finally {
    messageForm.querySelector("button")?.removeAttribute("disabled");
    userInput.focus();
  }
});

if (endBtn) {
  endBtn.addEventListener("click", (event) => {
    event.preventDefault();
    endChat();
  });
}
