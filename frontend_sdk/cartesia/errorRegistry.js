/**
 * Default error registry (mirror docs/generated/frontend_errors.json).
 * Regenerate with: python scripts/codegen_frontend_errors.py
 */
export const ERROR_REGISTRY = {
  prompt_fetch_failed: {
    code: 503,
    component: 'langfuse',
    message: "We're having trouble starting your session. Please try rejoining in a moment",
  },
  flow_config_validation_failed: {
    code: 422,
    component: 'config',
    message: "We couldn't continue with the interview. Please contact your recruiter to reschedule.",
  },
  session_resume_check_failed: {
    code: 503,
    component: 'backend',
    message: "We're having trouble continuing your session. Please try rejoining in a moment",
  },
  shl_code_failure: {
    code: 500,
    component: 'agent',
    message: "We're having trouble continuing your session. Please try rejoining in a moment",
  },
  silence_timeout: {
    code: 408,
    component: 'stt',
    message: "We can't hear you, can you please check you device or microphone setting once.",
  },
  stt_pipeline_failure: {
    code: 500,
    component: 'stt',
    message: "We're having trouble continuing your session. Please try rejoining in a moment",
  },
  llm_request_timed_out: {
    code: 504,
    component: 'llm',
    message: "We're having trouble continuing your session. Please try rejoining in a moment",
  },
  llm_api_error: {
    code: 502,
    component: 'llm',
    message: "We're having trouble continuing your session. Please try rejoining in a moment",
  },
  llm_rate_limit: {
    code: 502,
    component: 'llm',
    message: "We're having trouble continuing your session. Please try rejoining in a moment",
  },
  llm_empty_response: {
    code: 502,
    component: 'llm',
    message: "We're having trouble continuing your session. Please try rejoining in a moment",
  },
  retry_exhaustion: {
    code: 410,
    component: 'session',
    message:
      "We've reached the maximum number of attempts for this question. Your interview session has been ended. Please try rejoining in a moment.",
  },
};

/**
 * @param {string} failureId
 * @returns {{ code: number, component: string, message: string } | undefined}
 */
export function getRegistryEntry(failureId) {
  return ERROR_REGISTRY[failureId];
}
