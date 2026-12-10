# ADR-0001: Record architecture decisions as ADRs

- Status: accepted

## Context
The goal of this project is to understand WHY each AI-engineering choice is made
(models, embeddings, guardrails, auth, deployment), not just to ship a working app.

## Decision
Every non-trivial choice gets a short ADR (copy 0000-template.md) with the options compared and the
evidence. Choices are only marked "accepted" after they were measured on the golden set (quality)
or load-tested (performance), where that applies.
