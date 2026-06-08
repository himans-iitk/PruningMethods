"""RAMP LLM driver: prune (mask) + recover (compensator), eval on WikiText-2
and the RestoreLCC commonsense suite.

The three headline configs from the comparison plan:

    # 1. Wanda
    python -m ramp.llm.run_ramp --model meta-llama/Llama-2-7b-hf \\
        --mask wanda --compensator none --sparsity 0.5 --eval_ppl --eval_zero_shot

    # 2. Wanda + RestoreLCC
    python -m ramp.llm.run_ramp --model meta-llama/Llama-2-7b-hf \\
        --mask wanda --compensator restorelcc --rank 10 --sparsity 0.5 \\
        --eval_ppl --eval_zero_shot

    # 3. RAMP (recoverability-aware mask + RestoreLCC)
    python -m ramp.llm.run_ramp --model meta-llama/Llama-2-7b-hf \\
        --mask ramp --compensator restorelcc --rank 10 --sparsity 0.5 \\
        --eval_ppl --eval_zero_shot

All use C4 calibration and are evaluated with the same protocol, so the rows are
directly comparable. Reproduce the Wanda baseline (PPL ~= 6.92 @ 50%) first.
"""

from __future__ import annotations

import argparse
import json
import os
import time

from ramp.utils.logging_utils import append_result, get_logger

_log = get_logger("ramp.run")


def _label(mask, comp, selection="global"):
    # Selection rule matters for both Wanda and RAMP (per-row avoids the
    # global-selection tax), so disambiguate them by it. ramp_iterative is
    # inherently global, magnitude is unaffected.
    base = f"{mask}_{selection}" if mask in ("wanda", "ramp") else mask
    return base if comp == "none" else f"{base}+{comp}"


def main(args):
    t0 = time.time()
    from ramp.data.calibration import get_calibration
    from ramp.llm.model_loader import load_model
    from ramp.llm.prune_llm import _all_linears, prune

    _log.info("Loading %s (dtype=%s)", args.model, args.torch_dtype)
    model, tokenizer = load_model(args.model, torch_dtype=args.torch_dtype,
                                  use_flash=args.use_flash)

    calib = None
    if not (args.mask == "magnitude" and args.compensator == "none"):
        _log.info("Sampling calibration: %s n=%d seq=%d seed=%d",
                  args.calib_source, args.nsamples, args.seqlen, args.seed)
        calib = get_calibration(args.calib_source, tokenizer,
                                n_samples=args.nsamples, seq_len=args.seqlen,
                                seed=args.seed)

    alpaca = None
    if args.compensator in ("restorelcc_trained", "lora", "dora"):
        from ramp.llm.restorelcc_train import load_alpaca
        alpaca = load_alpaca(args.lcc_data)
        if args.lcc_max_samples:
            alpaca = alpaca[:args.lcc_max_samples]
        _log.info("loaded %d Alpaca samples for %s recovery",
                  len(alpaca), args.compensator)

    label = _label(args.mask, args.compensator, args.selection)
    _log.info("=== %s === mask=%s compensator=%s selection=%s sparsity=%s "
              "rank=%s topk=%s", label, args.mask, args.compensator,
              args.selection, args.sparsity, args.rank, args.topk_heads)
    model = prune(model, calib, sparsity=args.sparsity, mask_method=args.mask,
                  compensator=args.compensator, selection=args.selection,
                  rank=args.rank, topk_heads=args.topk_heads,
                  iter_rank=args.iter_rank, delta_s=args.delta_s,
                  sample_size=args.sample_size, tokenizer=tokenizer,
                  alpaca=alpaca, lcc_epochs=args.lcc_epochs, lcc_lr=args.lcc_lr,
                  lcc_batch=args.lcc_batch, lcc_seqlen=args.lcc_seqlen,
                  lora_r=args.lora_r, lora_lr=args.lora_lr)

    # Use the base-weight (mask) sparsity stashed by prune(); a PEFT-wrapped
    # model's adapters would otherwise distort a naive recount.
    achieved = getattr(model, "_ramp_sparsity", None)
    if achieved is None:
        total = sum(l.weight.numel() for l in _all_linears(model).values())
        zeros = sum((l.weight == 0).sum().item()
                    for l in _all_linears(model).values())
        achieved = zeros / max(total, 1)
    _log.info("achieved linear (mask) sparsity = %.4f", achieved)

    result = dict(experiment="llm", model=args.model, method=label,
                  sparsity=args.sparsity, pattern="unstructured",
                  compensator_rank=args.rank,
                  calib_source=args.calib_source, nsamples=args.nsamples,
                  seqlen=args.seqlen, seed=args.seed,
                  achieved_sparsity=round(achieved, 5),
                  extra_json=json.dumps({"mask": args.mask,
                                         "compensator": args.compensator,
                                         "selection": args.selection,
                                         "topk_heads": args.topk_heads}))

    if args.eval_ppl:
        from ramp.eval.perplexity import evaluate_wikitext2
        ppl = evaluate_wikitext2(model, tokenizer, seq_len=args.eval_seqlen)
        _log.info("WikiText-2 PPL: %.4f", ppl)
        result["wikitext2_ppl"] = round(ppl, 4)

    if args.eval_zero_shot:
        from ramp.eval.zero_shot import DEFAULT_TASKS, evaluate_zero_shot
        zs = evaluate_zero_shot(model, tokenizer, batch_size=args.eval_batch_size)
        accs = []
        for t in DEFAULT_TASKS:
            v = zs.get(t, {})
            acc = v.get("acc,none", v.get("acc"))
            if acc is not None:
                result[t] = round(float(acc), 4)
                accs.append(float(acc))
        if accs:
            result["zeroshot_avg"] = round(sum(accs) / len(accs), 4)
        _log.info("zero-shot: %s avg=%s",
                  {k: result.get(k) for k in DEFAULT_TASKS},
                  result.get("zeroshot_avg"))

    # Headline: zero-shot accuracy is RestoreLCC's primary metric (PPL secondary).
    _log.info("HEADLINE | %-26s | s=%.2f | zeroshot_avg=%s | wikitext2_ppl=%s",
              label, args.sparsity, result.get("zeroshot_avg", "NA"),
              result.get("wikitext2_ppl", "NA"))

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        model.save_pretrained(args.save_dir)
        tokenizer.save_pretrained(args.save_dir)

    if args.results_csv:
        append_result(result, args.results_csv)
        _log.info("Appended -> %s", args.results_csv)
    else:
        print(json.dumps(result, indent=2))
    _log.info("Total wall-clock: %.1fs", time.time() - t0)


def cli():
    p = argparse.ArgumentParser(prog="ramp.llm.run_ramp")
    p.add_argument("--model", required=True)
    p.add_argument("--mask",
                   choices=["ramp", "ramp_iterative", "wanda", "magnitude",
                            "sparsegpt"],
                   default="ramp",
                   help="'ramp' = single-shot |W|·std; 'ramp_iterative' = the "
                        "full closed-loop joint prune<->compensate<->feedback; "
                        "'sparsegpt' = OBS Hessian pruning baseline.")
    p.add_argument("--compensator",
                   choices=["none", "restorelcc", "restorelcc_trained",
                            "constant", "lora", "dora"],
                   default="none")
    p.add_argument("--lora_r", type=int, default=8,
                   help="LoRA/DoRA rank.")
    p.add_argument("--lora_lr", type=float, default=1e-4,
                   help="LoRA/DoRA learning rate.")
    p.add_argument("--lcc_data", default="data/alpaca_2000/train.pt",
                   help="trained RestoreLCC: Alpaca {text,label} list (.pt).")
    p.add_argument("--lcc_epochs", type=int, default=3)
    p.add_argument("--lcc_lr", type=float, default=1e-3)
    p.add_argument("--lcc_batch", type=int, default=4)
    p.add_argument("--lcc_seqlen", type=int, default=256)
    p.add_argument("--lcc_max_samples", type=int, default=2000)
    p.add_argument("--sparsity", type=float, default=0.5)
    p.add_argument("--selection", choices=["global", "per_row"], default="global")
    p.add_argument("--rank", type=int, default=10,
                   help="RestoreLCC lost-component rank k (Eq. 4).")
    p.add_argument("--iter_rank", type=int, default=16,
                   help="ramp_iterative: compensator subspace rank per round.")
    p.add_argument("--delta_s", type=float, default=0.05,
                   help="ramp_iterative: sparsity added per outer round.")
    p.add_argument("--sample_size", type=int, default=512,
                   help="ramp_iterative: buffered input rows per linear.")
    p.add_argument("--topk_heads", type=int, default=None,
                   help="compensate only the top-k heads by lost energy "
                        "(RestoreLCC use_topk_heads); default all heads.")
    p.add_argument("--calib_source", default="c4", choices=["c4"])
    p.add_argument("--nsamples", type=int, default=128)
    p.add_argument("--seqlen", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--torch_dtype", default="bfloat16",
                   choices=["bfloat16", "float16", "float32"])
    p.add_argument("--use_flash", action="store_true")
    p.add_argument("--eval_ppl", action="store_true")
    p.add_argument("--eval_zero_shot", action="store_true")
    p.add_argument("--eval_seqlen", type=int, default=2048)
    p.add_argument("--eval_batch_size", type=int, default=4)
    p.add_argument("--save_dir", default=None)
    p.add_argument("--results_csv", default="results/tables/main_results.csv")
    main(p.parse_args())


if __name__ == "__main__":
    cli()
