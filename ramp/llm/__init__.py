"""LLM integration for RAMP (GPU / SLURM only).

This subpackage wires the model-agnostic RAMP core (:mod:`ramp.recoverability`,
:mod:`ramp.joint_prune`) into HuggingFace causal LMs. It is intentionally kept
out of the import path of the CPU-runnable core so the synthetic experiments and
unit tests need no ``transformers`` install.

Status: scaffolded, not yet validated on a GPU. Run the smoke test first
(``scripts/smoke_test.sh`` on ``JackFram/llama-68m``) before any real model.
"""
