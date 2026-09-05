# Changelog

## 0.1.5

- Require `skeg-vector` 0.2 in `skeg-rigging-skeg`.
- Reopen an existing vector index when `meta.json` has not yet been flushed,
  instead of taking the create path and risking truncation.
- Propagate post-commit consolidation cleanup failures instead of silently
  discarding them.

## 0.1.4

- Persist the tenant sidecar on creation and recover an existing tenant whose
  sidecar is missing.
