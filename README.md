# agent

## Requirements

- [uv](https://docs.astral.sh/uv/)
- make

## Setup

```
make setup
cp .env.example .env              # then put your provider API key in .env
cp config.example.json config.json
```

## Development

```
make        # ruff, strict mypy, offline tests with coverage
make fix    # auto-fix lint and formatting
make live   # a few real, tiny model calls; needs OPENAI_API_KEY in .env
```
