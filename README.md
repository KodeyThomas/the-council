# The Council

A small language model, built from scratch in MLX, whose feed-forward layers hold experts grouped into philosophical schools. Each school has a dial. Fade a school, kill it, or blend two, and watch how the model's answers to moral dilemmas change.

**Status:** planning and setup. See [PLAN.md](PLAN.md) for the design, experiments and milestones.

## Founding schools
Classical utilitarianism · Kantian ethics · Aristotelian virtue · Care ethics · Classical pragmatism

Stoic and Existentialist schools are planned to join later as newcomers.

## Where the philosophy comes from
The model is trained from scratch, but its moral answers come from [Synth-Ethics](https://huggingface.co/datasets/PleIAs/synth-ethics) (PleIAs, Apache 2.0). Larger language models wrote that dataset, so the council's philosophy is inherited from them. It is a learning project, not a moral authority.

## Setup
```sh
uv sync
```
Requires Apple Silicon (MLX).

## Licence
MIT. Datasets keep their own licences.
