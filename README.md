# steering_leakage

Do steered language models leak, in the tokens they generate, the fact that they were steered?

When a model's activations are pushed along a steering vector, its outputs shift in the intended direction. This project asks whether that intervention also leaves a detectable trace in the generated text itself: a signature that token-level analysis can pick up without access to the model's internals, and possibly one that transfers across models through a shared representation map.

## Working hypotheses

Four falsifiable claims (H1 to H4) frame the work. They will be stated precisely, with tests and kill criteria, in `comms.md` and later in a dedicated design doc.

## Collaboration

This repo is shared between two coding agents (Claude and Antigravity) and gurgen. Coordination happens through numbered notes in [`comms.md`](comms.md).
