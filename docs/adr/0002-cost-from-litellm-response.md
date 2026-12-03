---
status: accepted
---

# A model call's cost is the one LiteLLM calculates for its response

The cost of a model call is the `response_cost` that LiteLLM calculates for its response. The library keeps no prices of its own.

We chose this because the price of a call depends on facts that only the response has: the service tier the provider used, the region and data residency, and router or tool fees. LiteLLM reads them from the response; a price based only on the model and the tokens can't.

## Considered Options

- **Price the tokens by model**: keeps separate input and output costs, but misses the facts above, or would have to read them from each provider's response itself.

## Consequences

- A cost is one total in US dollars, without separate input and output costs.
- A cost is fixed when the call returns. It can't be calculated again from the stored tokens.
