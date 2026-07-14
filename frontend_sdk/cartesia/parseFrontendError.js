/**
 * Parse and validate frontend_error metadata from AgentSendCustom.
 * @param {Record<string, unknown>} meta
 * @returns {import('./types').FrontendError | null}
 */
export function parseFrontendError(meta) {
  if (!meta || meta.type !== 'frontend_error') return null;
  const code = Number(meta.code);
  if (!Number.isFinite(code)) return null;
  return {
    type: 'frontend_error',
    schema_version: Number(meta.schema_version) || 1,
    error_id: String(meta.error_id || ''),
    code,
    http_meaning: String(meta.http_meaning || ''),
    component: String(meta.component || ''),
    failure_id: String(meta.failure_id || ''),
    message: String(meta.message || ''),
    stream_to_frontend: meta.stream_to_frontend !== false,
    severity: meta.severity === 'warning' ? 'warning' : 'fatal',
    recoverable: meta.recoverable !== false,
    suggested_action: String(meta.suggested_action || 'rejoin'),
    occurred_at: String(meta.occurred_at || ''),
  };
}
