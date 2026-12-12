"""Adapter correctness test: HF sequential vs ZipOmni streaming (same placement / Stage-PP).

Greedy decoding. With ``vocoder_chunk=None`` the streaming path must reproduce the exact
thinker text tokens and talker codec tokens of stock HF ``generate``.

  flock /tmp/zipomni_gpu.lock python tests/test_qwen_omni_adapter.py --model Qwen2.5-Omni-3B
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.common import MODELS, save_result  # noqa: E402
from zipomni.adapters.qwen_omni import QwenOmniAdapter  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen2.5-Omni-3B")
    ap.add_argument("--placements", default="single,stage_pp")
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--talker-max", type=int, default=600)
    args = ap.parse_args()
    prompt = "Please introduce yourself in two short sentences."
    report = {"model": args.model, "checks": []}
    for placement in args.placements.split(","):
        ad = QwenOmniAdapter(MODELS / args.model, placement=placement).load()
        inp = ad.prepare(prompt)
        ref = ad.generate_sequential(inp, max_new_tokens=args.max_new, talker_max_new_tokens=args.talker_max)
        rows = {"placement": placement, "sequential": ref.metrics, "text": ref.text}
        if placement == "single" or torch.cuda.device_count() > 1:
            for chunk in (None, 50):
                st = ad.generate_streaming(inp, max_new_tokens=args.max_new,
                                           talker_max_new_tokens=args.talker_max, vocoder_chunk=chunk)
                same_text = torch.equal(st.text_ids, ref.text_ids)
                rc, sc = ref.codes, st.codes
                same_codes = rc is not None and sc is not None and rc.shape == sc.shape and torch.equal(rc, sc)
                rows[f"streaming_chunk{chunk}"] = {"metrics": st.metrics, "same_text_ids": same_text,
                                                   "same_codes": same_codes,
                                                   "ref_codes_shape": list(rc.shape) if rc is not None else None,
                                                   "stream_codes_shape": list(sc.shape) if sc is not None else None}
                print(placement, chunk, "same_text", same_text, "same_codes", same_codes,
                      "ttfa", st.metrics.get("ttfa_s"), "e2e", st.metrics.get("e2e_s"),
                      "| seq ttfa", ref.metrics.get("ttfa_s"), "e2e", ref.metrics.get("e2e_s"))
        report["checks"].append(rows)
        del ad
        torch.cuda.empty_cache()
    save_result(f"adapter_tests/{args.model}_seq_vs_stream.json", report)


if __name__ == "__main__":
    main()
