# EvalBench - LLM Evaluation Platform

**Status: Planned.** This repository contains the project proposal only. Implementation has not started.

## Objective

Compare prompt and model versions on the same test cases before deciding which change to ship.

## Proposed technology stack

Python, FastAPI, Pydantic, PostgreSQL and a React dashboard

## Planned architecture

A run coordinator will freeze a dataset version and send cases to model adapters. Scoring workers will store responses, metrics and run settings together for comparison.

## Planned features

- Import JSONL cases with reference answers.
- Compare accuracy, latency and token cost against a baseline.
- Flag regressions and inspect individual responses.
