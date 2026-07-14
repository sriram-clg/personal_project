/**
 * Route Cartesia WebSocket messages; invoke onFrontendError for custom frontend_error events.
 */
import { parseFrontendError } from './parseFrontendError.js';

/**
 * @param {Record<string, unknown>} msg
 * @param {{ onFrontendError?: (err: import('./types').FrontendError) => void }} handlers
 * @returns {boolean} true if message was handled as frontend_error
 */
export function routeCartesiaCustomEvent(msg, handlers = {}) {
  const kind = msg.type ?? msg.event;
  if (kind !== 'custom') return false;
  const meta = /** @type {Record<string, unknown>} */ (msg.metadata ?? msg);
  if (meta?.type !== 'frontend_error') return false;
  const parsed = parseFrontendError(meta);
  if (parsed && handlers.onFrontendError) {
    handlers.onFrontendError(parsed);
  }
  return true;
}

/**
 * Dedupe repeated frontend_error emissions (5s window per failure_id+code).
 */
export function createFrontendErrorDeduper(windowMs = 5000) {
  let lastKey = '';
  let lastAt = 0;
  return {
    /**
     * @param {import('./types').FrontendError} err
     * @returns {boolean} true if should process
     */
    shouldEmit(err) {
      const key = `${err.failure_id}:${err.code}`;
      const now = Date.now();
      if (key === lastKey && now - lastAt < windowMs) return false;
      lastKey = key;
      lastAt = now;
      return true;
    },
    reset() {
      lastKey = '';
      lastAt = 0;
    },
  };
}
