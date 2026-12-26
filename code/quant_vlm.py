"""quant_vlm.py - Phase 5 post-training quantisation methods (registry Q01-Q04), first-pass check (S-fit).

    python p5/quant_vlm.py --model gptq      # gptq awq smoothquant llmint8
Model: Qwen2.5-VL-3B-Instruct (passed the Phase 3 check); the linear layers of the 36 language layers are quantised, the
image encoder, embeddings and output head are not. Calibration: 256 questions on synthetic scenes (other scenes than the
test). Test: Sort-of-CLEVR questions of Phase 3 (200 answers).
Metric: mean KL divergence of the next-token distribution to the unquantised model (16 last prompt positions of 100
questions). Reference: the plain rounding of the same number format without the method (table REF).
Pass: KL below the reference and accuracy above chance (0.35). Accuracy of all three models is in the notes.
gptq, awq and smoothquant are simulated: rounded values in 16-bit storage, so the stated size is computed from the number
format, not measured, and no speed-up is claimed. llmint8 uses the real 8-bit kernels of bitsandbytes.
"""
import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "p3")]
from p3common import finish, make_run, seed  # noqa: E402
from clevr_scenes import pick, scenes  # noqa: E402

NAME = "Qwen/Qwen2.5-VL-3B-Instruct"
TEST = os.environ.get("P5_NO_WEIGHTS") == "1"                                     # code test: tiny random model, no network
NOTES = {
    "gptq": "GPTQ (Frantar et al. 2023), own PyTorch code: 4-bit weights, one asymmetric scale per output channel, damping "
            "1 %, layer by layer on already quantised inputs, no activation order",
    "awq": "AWQ (Lin et al. 2024), own PyTorch code: 4-bit weights, asymmetric groups of 128, scale search over 20 ratios; "
           "simplified: the search minimises the output error of the linear layers themselves, no weight clipping",
    "smoothquant": "SmoothQuant (Xiao et al. 2023), own PyTorch code, alpha 0.5: 8-bit weights per channel and 8-bit "
                   "activations with one static scale per layer input",
    "llmint8": "LLM.int8() (Dettmers et al. 2022) through bitsandbytes, outlier threshold 6",
}
REF = {"gptq": "rounding to nearest, 4-bit per channel", "awq": "rounding to nearest, 4-bit groups of 128",
       "smoothquant": "8-bit weights and activations without smoothing", "llmint8": "the same 8-bit kernels without the "
       "outlier path (threshold 0)"}


class Data:
    """Chat inputs for the Phase 3 scenes."""

    def __init__(self, dev):
        self.dev = dev
        if not TEST:
            from transformers import AutoProcessor
            self.proc = AutoProcessor.from_pretrained(NAME)

    def make(self, img, q):
        if TEST:
            g = np.random.default_rng(abs(hash(q)) % 2 ** 32 + int(np.asarray(img).sum()) % 9973)
            return {"input_ids": torch.from_numpy(g.integers(10, 900, (1, 40))).to(self.dev)}
        m = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
        t = self.proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        return dict(self.proc(text=[t], images=[img], return_tensors="pt").to(self.dev))

    def text(self, ids):
        return "circle" if TEST else self.proc.batch_decode(ids, skip_special_tokens=True)[0]


def load(dev, **kw):
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration as M
    if TEST:
        c = Qwen2_5_VLConfig()
        t = c.text_config
        t.hidden_size, t.intermediate_size, t.num_hidden_layers, t.vocab_size = 512, 1024, 2, 1000
        t.num_attention_heads, t.num_key_value_heads, t.layer_types = 4, 2, t.layer_types[:2]
        t.bos_token_id, t.eos_token_id = 1, 2
        v = c.vision_config
        v.depth, v.hidden_size, v.num_heads, v.out_hidden_size, v.intermediate_size = 1, 32, 2, 512, 64
        torch.manual_seed(0)
        m = M(c).to(dev)
        with torch.no_grad():                                                     # outlier channels, as in real models
            for p in m.model.language_model.layers.parameters():
                if p.dim() == 2:
                    p[:, ::37] *= 6
        return m.eval()
    if kw:
        return M.from_pretrained(NAME, dtype=torch.float16, device_map={"": 0}, **kw).eval()
    return M.from_pretrained(NAME, dtype=torch.bfloat16).to(dev).eval()


def layers(m):
    return m.model.language_model.layers


@torch.no_grad()
def logprobs(m, items):
    out = []
    for x in items:
        lo = m(**x, use_cache=False).logits[0, -16:].float()
        out.append(lo.log_softmax(-1).half().cpu())
    return out


def kl(p, q):
    return float(np.mean([(a.float().exp() * (a.float() - b.float())).sum(-1).mean().item() for a, b in zip(p, q)]))


@torch.no_grad()
def accuracy(m, D, test):
    ok = []
    for img, qs in test:
        for q, opts, ans in qs:
            x = D.make(img, q)
            o = m.generate(**x, max_new_tokens=2 if TEST else 12, do_sample=False)
            ok.append(pick(D.text(o[:, x["input_ids"].shape[1]:]), opts) == ans)
    return float(np.mean(ok))


# ------------------------------------------------------------------ number formats
def q_asym(w, bits):
    """Asymmetric min-max rounding over the last dimension; returns the rounded weights."""
    lo, hi = w.amin(-1, keepdim=True).clamp(max=0), w.amax(-1, keepdim=True).clamp(min=0)
    s = ((hi - lo) / (2 ** bits - 1)).clamp(min=1e-9)
    z = (-lo / s).round()
    return ((w / s).round() + z).clamp(0, 2 ** bits - 1).sub(z) * s


def q_group(w, bits=4, g=128):
    n = w.shape[1]
    pad = (-n) % g
    x = torch.cat([w, w.new_zeros(len(w), pad)], 1).view(len(w), -1, g)
    return q_asym(x, bits).reshape(len(w), -1)[:, :n]


def q_sym(w, s):
    return (w / s).round().clamp(-127, 127) * s


def gptq(W, H):
    """Block-wise GPTQ; W: out x in (float32), H: in x in."""
    W, n, bits = W.clone(), W.shape[1], 4
    lo, hi = W.amin(1).clamp(max=0), W.amax(1).clamp(min=0)
    s = ((hi - lo) / (2 ** bits - 1)).clamp(min=1e-9)
    z = (-lo / s).round()
    dead = H.diag() == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    d = torch.arange(n, device=W.device)
    H[d, d] += 0.01 * H.diag().mean()
    for _ in range(4):                                                            # more damping only if it is not solvable
        L, bad = torch.linalg.cholesky_ex(H)
        Hi, bad2 = torch.linalg.cholesky_ex(torch.cholesky_inverse(L), upper=True)
        if not bad and not bad2 and torch.isfinite(Hi).all():
            break
        H[d, d] += 0.05 * H.diag().mean()
    else:
        raise RuntimeError("GPTQ: Hessian not positive definite")
    Q = torch.zeros_like(W)
    for a in range(0, n, 128):
        b = min(a + 128, n)
        w, h, E = W[:, a:b].clone(), Hi[a:b, a:b], torch.zeros_like(W[:, a:b])
        for i in range(b - a):
            q = (((w[:, i] / s).round() + z).clamp(0, 2 ** bits - 1) - z) * s
            Q[:, a + i] = q
            e = (w[:, i] - q) / h[i, i]
            w[:, i:] -= e[:, None] * h[i, i:][None]
            E[:, i] = e
        W[:, b:] -= E @ Hi[a:b, b:]
    return Q


# ------------------------------------------------------------------ layer-wise pass over the calibration data
class Stop(Exception):
    pass


def linears(layer):
    return {n: x for n, x in layer.named_modules() if isinstance(x, nn.Linear)}


@torch.no_grad()
def walk(m, calib, visit, collect, requantised):
    """Runs the language layers one after the other. collect(name, x) gets the inputs of every linear layer, then
    visit(index, layer) may change the weights; the next layer sees the outputs of the changed layer if requantised."""
    L = layers(m)
    got = []

    def catch(mod, args, kw):
        got.append((args, kw))
        raise Stop
    h = L[0].register_forward_pre_hook(catch, with_kwargs=True)
    for x in calib:
        try:
            m(**x, use_cache=False)
        except Stop:
            pass
    h.remove()
    hid = [(a[0] if a else k["hidden_states"]) for a, k in got]
    rest = [(a[1:], {n: v for n, v in k.items() if n != "hidden_states"}) for a, k in got]
    for i, layer in enumerate(L):
        hs = [x.register_forward_pre_hook(lambda mod, a, n=n: collect(n, a[0])) for n, x in linears(layer).items()]
        first = lambda o: o[0] if isinstance(o, tuple) else o
        out = [first(layer(v, *a, **k)) for v, (a, k) in zip(hid, rest)]
        for x in hs:
            x.remove()
        visit(i, layer)
        hid = [first(layer(v, *a, **k)) for v, (a, k) in zip(hid, rest)] if requantised else out


@torch.no_grad()
def apply_gptq(m, calib, run):
    H = {}

    def collect(n, x):
        x = x.reshape(-1, x.shape[-1]).float()
        H[n] = H.get(n, 0) + x.T @ x

    def visit(i, layer):
        for n, l in linears(layer).items():
            l.weight.copy_(gptq(l.weight.float(), H.pop(n)).to(l.weight.dtype))
        run.log(i, layer=i)
    walk(m, calib, visit, collect, True)


@torch.no_grad()
def apply_awq(m, calib, run):
    X = {}

    def collect(n, x):
        x = x.reshape(-1, x.shape[-1])
        X.setdefault(n, []).append(x[torch.randperm(len(x), device=x.device)[:16]].float())

    def visit(i, layer):
        lin = linears(layer)
        groups = {}
        for n in lin:                                                             # layers with the same input share a scale
            k = "qkv" if re.search(r"\.[qkv]_proj", n) else "ffn" if re.search(r"(gate|up)_proj", n) else n
            groups.setdefault(k, []).append(n)
        for ns in groups.values():
            x = torch.cat(X[ns[0]])
            mean = x.abs().mean(0).clamp(min=1e-5)
            wn = torch.cat([lin[n].weight.float().abs() / lin[n].weight.float().abs().amax(1, keepdim=True).clamp(min=1e-9)
                            for n in ns]).mean(0).clamp(min=1e-5)
            best = (np.inf, None)
            for r in range(20):
                s = mean ** (r / 20) / wn ** (1 - r / 20) if r else torch.ones_like(mean)
                s = s / (s.max() * s.min()).sqrt()
                e = 0.0
                for n in ns:
                    w = lin[n].weight.float()
                    e += ((x @ (q_group(w * s) / s - w).T) ** 2).mean().item()
                if e < best[0]:
                    best = (e, s)
            for n in ns:
                w = lin[n].weight.float()
                lin[n].weight.copy_((q_group(w * best[1]) / best[1]).to(lin[n].weight.dtype))
        X.clear()
        run.log(i, layer=i)
    walk(m, calib, visit, collect, False)


@torch.no_grad()
def apply_w8a8(m, calib, run, smooth):
    A = {}

    def collect(n, x):
        v = x.reshape(-1, x.shape[-1]).abs().amax(0).float()
        A[n] = torch.maximum(A[n], v) if n in A else v

    def visit(i, layer):
        lin = linears(layer)
        for n, l in lin.items():
            a, w = A[n].clamp(min=1e-5), l.weight.float()
            s = torch.ones_like(a)
            if smooth:
                same = [k for k in lin if A[k].shape == a.shape and torch.equal(A[k], A[n])]      # shared input
                wm = torch.stack([lin[k].weight.float().abs().amax(0) for k in same]).amax(0).clamp(min=1e-5)
                s = (a ** 0.5 / wm ** 0.5).clamp(min=1e-5)
            W = w * s
            l.new = (q_sym(W, W.abs().amax(1, keepdim=True).clamp(min=1e-9) / 127) / s, (a / s).max() / 127, s)
        for l in lin.values():
            W, sa, s = l.new
            l.weight.copy_(W.to(l.weight.dtype))
            l.register_forward_pre_hook(lambda mod, x, sa=sa, s=s: ((q_sym(x[0].float() / s, sa) * s).to(x[0].dtype),))
            del l.new
        A.clear()
        run.log(i, layer=i)
    walk(m, calib, visit, collect, False)


@torch.no_grad()
def plain(m, method):
    for layer in layers(m):
        for l in linears(layer).values():
            w = l.weight.float()
            l.weight.copy_((q_asym(w, 4) if method == "gptq" else q_group(w)).to(l.weight.dtype))


def size_gb(m, method):
    """Size of the quantised layers and of the whole model from the number format (scales in 16 bit)."""
    tot = sum(p.numel() for p in m.parameters())
    lin = [l for layer in layers(m) for l in linears(layer).values()]
    n = sum(l.weight.numel() for l in lin)
    bits = 8 if method == "smoothquant" else 4
    ov = sum(l.weight.numel() / 128 if method == "awq" else l.weight.shape[0] for l in lin) * 20 / 8
    return tot * 2 / 1e9, ((tot - n) * 2 + n * bits / 8 + ov) / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--calib", type=int, default=256)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--max-min", type=float, default=120)
    a = ap.parse_args()
    s, M = seed(), a.model
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run = make_run(f"quant_{M}", "QUANT", "S-fit", a.max_min)
    D = Data(dev)
    test = scenes(a.n, seed=s)                                                    # seed 777 = the scenes of Phase 3
    items = [D.make(im, q[i % 2][0]) for i, (im, q) in enumerate(test[:100])]
    cal = [D.make(im, q[i % 2][0]) for i, (im, q) in enumerate(scenes(a.calib, seed=s + 100000))]
    m = load(dev)
    full, small = size_gb(m, M)
    base = logprobs(m, items)
    acc = {"unquantised": accuracy(m, D, test)}
    res = {}
    for which in ("reference", "method"):
        if M == "llmint8":
            from transformers import BitsAndBytesConfig
            del m
            torch.cuda.empty_cache()
            m = load(dev, quantization_config=BitsAndBytesConfig(
                load_in_8bit=True, llm_int8_threshold=6.0 if which == "method" else 0.0,
                llm_int8_skip_modules=["visual", "lm_head"]))
            small = m.get_memory_footprint() / 1e9
        else:
            if which == "method":
                del m
                if dev == "cuda":
                    torch.cuda.empty_cache()
                m = load(dev)
            if M == "smoothquant":
                apply_w8a8(m, cal, run, which == "method")
            elif which == "reference":
                plain(m, M)
            else:
                (apply_gptq if M == "gptq" else apply_awq)(m, cal, run)
        res[which] = kl(base, logprobs(m, items))
        acc[which] = accuracy(m, D, test)
    v, r = res["method"], res["reference"]
    ok = v < r and (acc["method"] > 0.35 or TEST)
    finish(run, "pass" if ok else "fail", "closer to the unquantised model than plain rounding" if ok else
           ("not closer to the unquantised model than plain rounding" if v >= r else "accuracy not above chance"),
           "KL to the unquantised model (lower is better)", round(v, 6), round(r, 6),
           f"{NOTES[M]}; {NAME if not TEST else 'TINY RANDOM MODEL (code test)'}; reference = {REF[M]}; accuracy on "
           f"{2 * len(test)} questions: unquantised {acc['unquantised']:.3f}, reference {acc['reference']:.3f}, method "
           f"{acc['method']:.3f}; model size {full:.2f} GB in 16 bit -> {small:.2f} GB "
           f"({'measured' if M == 'llmint8' else 'computed'}, image encoder and embeddings stay in 16 bit)")
    print(f"quant_{M}: {'pass' if ok else 'fail'} KL {v:.5f} (reference {r:.5f}) | accuracy {acc} | {full:.2f} -> {small:.2f} GB")


if __name__ == "__main__":
    main()
