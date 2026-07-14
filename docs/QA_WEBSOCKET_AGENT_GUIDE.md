# QA Documentation for Brandy

This document explains how to connect to the deployed Cartesia agent, Brandy, via websocket and the events exchanged over that connection.

A client harness interacts with the agent as a live voice event stream. Audio is sent to the agent over the websocket, audio is received back over the websocket, and the agent also emits `custom` events that tell you:

We describe:

- How to establish connection with the agent
- How to send a specific config, used for testing different flows
- Agent State: Listening, Thinking, Speaking
- Call start events
- Events received from the agent side
- How handoffs work, including which state of the interview is currently active
- Call end events

## 1. How to establish connection with the agent?

To connect to the deployed Brandy agent, the client needs three things:

- `agent_id`
- Cartesia `api_key`
- a short-lived access `token` generated from that API key

The connection flow is:

1. Keep the deployed Brandy `agent_id` available in your client.
2. Keep a valid Cartesia `api_key` available in your client or test harness.
3. Exchange the API key for a short-lived access token using Cartesia's REST API.
4. Open a websocket connection to the specific agent using the `agent_id`.
5. Pass the access token as a query parameter when opening the websocket.
6. Once the socket is open, start the session by sending the `call_started` event.

Example JavaScript:

```javascript
const CARTESIA_API_BASE = "https://api.cartesia.ai";
const agentId = "agent_your_agent_id";
const apiKey = "sk_car_your_api_key";

async function connectToAgent() {
  if (!agentId || !apiKey) {
    throw new Error("agentId and apiKey are required");
  }

  // 1. Exchange API key for a short-lived access token
  const tokenRes = await fetch(`${CARTESIA_API_BASE}/access-token`, {
    method: "POST",
    headers: {
      "Cartesia-Version": "2026-03-01",
      "Content-Type": "application/json",
      "X-API-Key": apiKey,
    },
    body: JSON.stringify({}),
  });

  if (!tokenRes.ok) {
    throw new Error(`Token fetch failed: ${tokenRes.status}`);
  }

  const { token } = await tokenRes.json();

  // 2. Connect to the deployed agent over websocket using the agent id
  const wsUrl =
    `wss://api.cartesia.ai/agents/stream/${agentId}` +
    `?access_token=${encodeURIComponent(token)}`;

  const socket = new WebSocket(wsUrl);

  socket.onopen = () => {
    console.log("Connected to Brandy");
  };

  socket.onmessage = (event) => {
    const msg = JSON.parse(event.data);
    console.log("Received event:", msg);
  };

  socket.onerror = (event) => {
    console.error("WebSocket error", event);
  };

  socket.onclose = () => {
    console.log("Connection closed");
  };

  return socket;
}
```

## 2. Config source used by the agent

The agent expects flow config at call start.

At runtime, the code chooses config in this order:

1. `call_started.metadata.flow_config`
2. config previously loaded via `POST /api/config/load`
3. server fallback config

The most reliable approach is to send the full config inside the initial `call_started` event over the websocket.

This is when the agent expects it:

- the websocket connection is established first
- the client then sends `call_started`
- if `metadata.flow_config` is present in that `call_started` payload, the server reads it immediately and uses it for that session

In other words, the config is not sent as a separate websocket setup event. It is sent inside the `call_started` event payload.

Example:

```json
{
  "type": "call_started",
  "call_id": "test-call-001",
  "agent_call_id": "test-call-001",
  "from": "tester",
  "to": "brandy",
  "metadata": {
    "user_id": "user-001",
    "project_id": "project-001",
    "flow_config": {
      "flow_id": "flow_001",
      "version": "1.0.0",
      "company_context": {},
      "agent_capabilities": {},
      "nodes": {},
      "edges": [],
      "start_node": "node_opening",
      "end_node": "node_closing"
    }
  }
}
```

## 3. Events received by the client over websocket

Audio from the browser goes to the agent as audio chunks over the websocket. In addition to audio, the client receives `custom` events generated in the codebase using `AgentSendCustom`. These arrive on the websocket with the useful application payload inside `metadata`.

Typical wire shape:

```json
{
  "type": "custom",
  "metadata": {
    "type": "<event_type>"
  }
}
```

The client should branch on `metadata.type`.

The main `AgentSendCustom` event types currently emitted by the codebase are:

- `call_started`: Echo that the call has started; also includes `session_id`.
- `call_ended`: Echo that the call has ended.
- `user_turn_started`: Echo that the user has started speaking.
- `user_turn_ended`: Echo that the user has finished speaking.
- `user_text_sent`: Echo that recognized user transcript text was received.
- `agent_turn_started`: Echo that an agent turn has started.
- `agent_turn_ended`: Echo that an agent turn has ended.
- `agent_text_sent`: Echo of agent text delivery events from the transport layer.
- `agent_state`: Tells the client whether the agent is currently `listening`, `thinking`, or `speaking`.
- `transcript`: Streams transcript text corresponding to the agent's spoken output.
- `tool_call`: Tells the client that the agent invoked a tool and includes `tool_name` and `tool_args`.
- `tool_returned`: Tells the client that a tool finished and includes `tool_name` and `result`.
- `agent_handoff`: Tells the client that the flow has moved to a new node/question.

## 4. How to know the current state of the interview (Module type, Module id, Question id)?

The most important event for tracking interview position is `agent_handoff`.

This event is emitted as a websocket `custom` event and its useful payload is inside `metadata`. It tells the client which part of the flow is active after a handoff.

Typical shape:

```json
{
  "type": "custom",
  "metadata": {
    "type": "agent_handoff",
    "node_id": "node_screen",
    "question_id": "KO_AGE_01",
    "frontend_mode": "interview"
  }
}
```

Meaning of the fields:

- `node_id`: The active flow node after the handoff.
- `question_id`: The active question inside that node, when the next target is a question-bearing module.

## 5. Example events

### `call_started`

```json
{
  "type": "custom",
  "metadata": {
    "type": "call_started",
    "session_id": "call_12345678-1234-1234-1234-123456789abc"
  }
}
```

### `call_ended`

```json
{
  "type": "custom",
  "metadata": {
    "type": "call_ended"
  }
}
```

### `agent_turn_started`

```json
{
  "type": "custom",
  "metadata": {
    "type": "agent_turn_started"
  }
}
```

### `agent_turn_ended`

```json
{
  "type": "custom",
  "metadata": {
    "type": "agent_turn_ended"
  }
}
```

### `agent_text_sent`

```json
{
  "type": "custom",
  "metadata": {
    "type": "agent_text_sent"
  }
}
```

### `agent_state`

```json
{
  "type": "custom",
  "metadata": {
    "type": "agent_state",
    "state": "speaking"
  }
}
```
