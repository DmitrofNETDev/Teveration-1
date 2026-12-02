"""The "image" GGUF of Teveration 1: everything except the language model and the vision tower.

Tensor names are the PyTorch names of the Jeveration checkpoint (head.*, code_head.*, dense_*), `decoder.*` for the 512-px
source decoder (it also serves text-to-image) and `clip.*` for the CLIP text tower.

What is folded at export time, because it is a constant of the released checkpoint:

    * the masked share t of the random state takes 129 values (k / 128), so everything that only depends on t is stored as
      a table over k: the vector added to every decision token (`gen.tc`), and the adaLN shifts / scales / gates of the
      image head (`head.ada`, `head.ada_f`). The time MLPs, the condition MLP and the adaLN linears are not needed.
    * the standardised codebook the random state is drawn from (`gen.codebook_std`)
    * 1 x 1 convolutions are stored as linears

Metadata: the prompt templates as token ids, the instructions of every task, CLIP's BPE vocabulary and merges.
"""
import gzip
import json
import os
import sys

import torch


def export_image(a, gguf, add):
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(repo, "third_party", "Jeveration"))
    import open_clip
    from jeveration import config
    from jeveration.heads import CondEmbed, ImageHead, TimeMLP
    from jeveration.prompts import PromptTokenizer, SourcePromptTokenizer
    from safetensors import safe_open
    from transformers import AutoTokenizer
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = a.sources + "/models/"
    big, small = ("Q4_0", "Q8_0") if a.type == "Q" else ("F32", "F32")
    full = torch.load(m + "official/jeveration.pt", map_location="cpu", mmap=True, weights_only=True)
    ck = {k: v.float() for k, v in full["ema"].items() if not k.endswith((".lora_A", ".lora_B"))}
    path = f"{a.out}/Teveration-1-image-{'Q4_0' if a.type == 'Q' else 'F32'}.gguf"
    w = gguf.GGUFWriter(path, arch="teveration")
    w.add_string("general.name", "Teveration-1 image head and decoder")
    w.add_string("general.type", "model")
    w.add_uint32("teveration.num_codes", config.NUM_CODES)
    w.add_uint32("teveration.code_dim", config.CODE_DIM)
    w.add_uint32("teveration.codebook_size", config.CODEBOOK_SIZE)
    w.add_float32("teveration.mask_prob", config.MASK_PROB)
    w.add_float32("teveration.state_noise", config.STATE_NOISE)
    w.add_uint32("teveration.head.width", config.HEAD_WIDTH)
    w.add_uint32("teveration.head.depth", config.HEAD_DEPTH)
    w.add_uint32("teveration.head.heads", config.HEAD_HEADS)
    w.add_uint32("teveration.max_prompt_tokens", config.MAX_PROMPT_TOKENS)

    # ---- prompts ---------------------------------------------------------------------------------------------------------------
    tok = AutoTokenizer.from_pretrained(m + "Qwen3.5-4B")
    pt, st = PromptTokenizer(tok), SourcePromptTokenizer(tok)
    w.add_array("teveration.t2i.head", [int(x) for x in pt.head_ids])
    w.add_array("teveration.t2i.tail", [int(x) for x in pt.tail_ids])
    w.add_array("teveration.src.head", [int(x) for x in st.head_ids])
    w.add_array("teveration.src.mid", [int(x) for x in st.mid_ids])
    w.add_array("teveration.src.tail", [int(x) for x in st.tail_ids])
    tasks = list(config.I2I_TASKS)
    w.add_array("teveration.i2i.tasks", tasks)
    # per task: the instruction the generator reads ({cap} = caption), the text the decoder reads ("{cap}" = the caption)
    gen_text, dec_text = [], []
    for t in tasks:
        if t in config.STYLE_INSTRUCTIONS:
            gen_text.append(config.STYLE_PREFIX + config.STYLE_INSTRUCTIONS[t])
            dec_text.append(config.STYLE_INSTRUCTIONS[t])
        else:
            ins = config.I2I_INSTRUCTIONS[t][0]
            gen_text.append(ins)
            dec_text.append("{cap}" if "{cap}" in ins else ins)
    w.add_array("teveration.i2i.instruction", gen_text)
    w.add_array("teveration.i2i.decoder_text", dec_text)
    w.add_array("teveration.i2i.decoder_task", [int(config.DECODER_TASK_ID[t]) for t in tasks])
    w.add_array("teveration.dense.tasks", list(config.DENSE_TASKS))
    w.add_array("teveration.dense.instruction", [config.DENSE_INSTRUCTIONS[t] for t in config.DENSE_TASKS])
    w.add_array("teveration.dense.channels", [int(config.DENSE_CHANNELS[t]) for t in config.DENSE_TASKS])
    w.add_array("teveration.dense.classes", list(config.NYU13))
    w.add_array("teveration.dense.input_hw", [int(x) for x in config.DENSE_INPUT_HW])
    w.add_uint32("teveration.dense.cell", config.DENSE_CELL)
    w.add_uint32("teveration.dense.sub", config.DENSE_SUB)

    # ---- CLIP tokenizer --------------------------------------------------------------------------------------------------------
    stok = open_clip.tokenizer.SimpleTokenizer()
    vocab = [None] * len(stok.encoder)
    for s, i in stok.encoder.items():
        vocab[i] = s
    merges = [" ".join(p) for p, _ in sorted(stok.bpe_ranks.items(), key=lambda kv: kv[1])]
    w.add_array("clip.vocab", vocab)
    w.add_array("clip.merges", merges)
    w.add_uint32("clip.context_length", 77)

    # ---- generator inputs: tables over k = 128 t -------------------------------------------------------------------------------
    hidden = ck["z_in.weight"].shape[0]

    def module(cls, prefix, *args):
        mod = cls(*args)
        mod.load_state_dict({k[len(prefix):]: v for k, v in ck.items() if k.startswith(prefix)})
        return mod.to(dev).eval()
    t_mlp, h_mlp, cond = module(TimeMLP, "t_mlp.", hidden), module(TimeMLP, "h_mlp.", hidden), module(CondEmbed, "cond.")
    head = module(ImageHead, "head.", hidden)
    t = torch.arange(config.NUM_CODES + 1, device=dev, dtype=torch.float32) / config.NUM_CODES
    c = cond(t)
    add(w, gguf, "gen.tc", t_mlp(t) + h_mlp(torch.zeros_like(t)))                                     # [129, hidden]
    sc = torch.nn.functional.silu(c)
    add(w, gguf, "head.ada", torch.stack([b.ada(sc) for b in head.blocks]).to(torch.float16), "F16")   # [depth, 129, 6 width]
    add(w, gguf, "head.ada_f", head.ada_f(sc))                                                        # [129, 2 width]
    for k in ("z_in.weight", "z_in.bias", "z_pos", "mask_emb", "dense_queries"):
        add(w, gguf, "gen." + k, ck[k])
    with safe_open(m + "tatitok/model.safetensors", "pt") as f:
        cb = f.get_tensor("quantize.embedding.weight").float()
    add(w, gguf, "gen.codebook", cb)
    add(w, gguf, "gen.codebook_std", (cb.to(torch.float16).float() - full["lat_mean"].float().view(1, -1)) / full["lat_std"].float().view(1, -1))

    # ---- image head, code branches, dense heads --------------------------------------------------------------------------------
    for k, v in ck.items():
        if k.startswith(("t_mlp.", "h_mlp.", "cond.", "z_in.", "z_pos", "mask_emb", "dense_queries")) or ".ada" in k:
            continue
        q = "F32"
        if v.dim() == 2 and v.numel() >= 500_000:
            q = big if k.startswith("head.blocks.") else small
        add(w, gguf, k, v, q, dev)

    # ---- decoder ---------------------------------------------------------------------------------------------------------------
    sd = torch.load(m + "official/source_decoder512.pt", map_location="cpu", mmap=True, weights_only=True)
    sd = sd.get("ema_plain", sd)
    for k, v in sd.items():
        v = v.float()
        if k == "ffn.0.weight":                                # 1 x 1 convolution
            v = v.reshape(v.shape[0], v.shape[1])
        q = small if (v.dim() == 2 and v.numel() >= 500_000) else "F32"
        add(w, gguf, "decoder." + k, v, q, dev)

    # ---- CLIP text tower -------------------------------------------------------------------------------------------------------
    clip = open_clip.create_model(config.CLIP_ARCH, force_quick_gelu=True, pretrained=os.path.join(m + "clip", "open_clip_model.safetensors"))
    del clip.visual
    for k, v in clip.state_dict().items():
        if k in ("attn_mask", "logit_scale", "text_projection"):          # the mask is causal, the projection is not used
            continue
        v = v.float()
        q = big if ((k.startswith("transformer.") and v.dim() == 2 and v.numel() >= 400_000) or k == "token_embedding.weight") else "F32"
        add(w, gguf, "clip." + k, v, q, dev)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    json.dump({"t2i_head": pt.head_ids, "t2i_tail": pt.tail_ids}, open(os.path.join(a.out, "prompt_ids.json"), "w"))
    return path
