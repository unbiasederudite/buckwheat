---
status: accepted
---

# An empty response marks a failed Turn, and its error is not stored

A Turn that fails or is cancelled is stored without response messages, and only if a model call was recorded in it, so that the Session's spend stays right. A Turn without one ran nothing and spent nothing: it is an attempt, which the logs record. Having none is what marks it as failed: an Agent must return at least one Message. The error is raised to the caller and logged, not stored, because the library never read it.

## Considered Options

- **An `error_message` field**: a second sign of failure that could contradict the response.
- **A completed and a failed kind of Turn**: more types for users and SessionStores, to keep a text nothing reads.
- **Store every started Turn**: keeps records that nothing reads and that add nothing to the spend.
