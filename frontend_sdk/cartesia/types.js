/** @typedef {'frontend_error'} FrontendErrorType */

/**
 * @typedef {Object} FrontendError
 * @property {FrontendErrorType} type
 * @property {number} schema_version
 * @property {string} error_id
 * @property {number} code
 * @property {string} http_meaning
 * @property {string} component
 * @property {string} failure_id
 * @property {string} message
 * @property {boolean} stream_to_frontend
 * @property {'fatal'|'warning'} severity
 * @property {boolean} recoverable
 * @property {string} suggested_action
 * @property {string} occurred_at
 */

export {};
