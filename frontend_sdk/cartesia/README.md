# Cartesia frontend error SDK (portable)

Copy this folder into your production frontend. Handles `AgentSendCustom` events with `metadata.type === "frontend_error"`.

## Usage

```javascript
import { routeCartesiaCustomEvent, createFrontendErrorDeduper } from './cartesia/cartesiaEventRouter.js';
import { parseHttpFrontendError } from './cartesia/parseHttpFrontendError.js';

const dedupe = createFrontendErrorDeduper();

function handleServerEvent(msg) {
  if (routeCartesiaCustomEvent(msg, {
    onFrontendError: (err) => {
      if (!dedupe.shouldEmit(err)) return;
      showErrorOverlay(err);
      if (err.severity === 'fatal') stopMicAndCloseSocket();
    },
  })) return;
  // ... existing custom handlers
}

// Pre-connect config load
const res = await fetch('/api/config/load', { method: 'POST', body: JSON.stringify(config) });
if (!res.ok) {
  const body = await res.json();
  const err = parseHttpFrontendError(body.detail);
  if (err) showErrorOverlay(err);
}
```

Registry source: run `python scripts/codegen_frontend_errors.py` in nextgen_cartetia.
