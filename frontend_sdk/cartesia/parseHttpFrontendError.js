/**
 * Extract frontend_error from FastAPI HTTP error detail.
 * @param {unknown} detail
 * @returns {import('./types').FrontendError | null}
 */
import { parseFrontendError } from './parseFrontendError.js';

export function parseHttpFrontendError(detail) {
  if (!detail) return null;
  if (typeof detail === 'object' && detail !== null) {
    const fe = /** @type {{ frontend_error?: Record<string, unknown> }} */ (detail).frontend_error;
    if (fe) return parseFrontendError(fe);
    if (/** @type {{ type?: string }} */ (detail).type === 'frontend_error') {
      return parseFrontendError(/** @type {Record<string, unknown>} */ (detail));
    }
  }
  return null;
}
