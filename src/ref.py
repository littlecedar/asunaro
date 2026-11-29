"""From-scratch PyTorch reference for thinkingmachines/Inkling-2-Mini (text tower only).

Loads the original mixed NVFP4/MXFP8 safetensors, dequantizes experts as transformers'
Inkling2LoopDequantizeExperts does, renames keys to the HF convention, implements the
decoder of src/transformers/models/inkling2_loop.

No KV cache: every call is a full prefill. Only correctness validation uses this.
"""
import json, math, re, struct
import torch
import torch.nn.functional as F

BF16 = torch.bfloat16
F32 = torch.float32
H = 2304
NH = 24
NKV = 8
D_HEAD = 128
D_REL = 16
REL_EXTENT = 1024
SWA = 1024
VOCAB = 201024
UNPADDED = 200058
N_EXPERTS = 128
TOP_K = 8
INTER = 1152
ROUTE_SCALE = 8.0
EPS = 1e-6
QK_CLIP = 22.627416997969522
REL_CLIP = 8.0
LOG_FLOOR = 8192
LOG_ALPHA = 0.1
GATE_SOFT = 4.0
UP_SOFT = 25.0
FINAL_SOFT = 30.0
BLOCK = 6
LOOP_START, LOOP_END, LOOP_PASSES = 6, 18, 3
FULL_LAYERS = {5, 11, 17, 23}

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def fp8_e4m3_lut():
    out = torch.zeros(256, dtype=F32)
    for b in range(256):
        sign = -1.0 if b & 0x80 else 1.0
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        out[b] = sign * ((mant / 8.0) * 2.0**-6 if exp == 0 else (1.0 + mant / 8.0) * 2.0 ** (exp - 7))
    return out


E4M3 = fp8_e4m3_lut()


# ---------------------------------------------------------------------------
# checkpoint name -> HF name
# ---------------------------------------------------------------------------
def hf_name(ck):
    if ck.startswith("model.llm.unembed."):
        return "lm_head." + ck[len("model.llm.unembed."):]
    if ck == "model.llm.embed.weight":
        return "model.embed_tokens.weight"
    if ck.startswith("model.llm.embed_norm."):
        return "model.embed_tokens.embed_norm." + ck[len("model.llm.embed_norm."):]
    if ck.startswith("model.llm.attn_res.mlp_queries."):
        return "model.layers.%d.mlp_input.query" % int(ck.rsplit(".", 1)[1])
    if ck.startswith("model.llm.attn_res.attn_queries."):
        return "model.layers.%d.attention_input.query" % (int(ck.rsplit(".", 1)[1]) + 1)
    if ck == "model.llm.attn_res.output_query":
        return "model.final_input.query"
    if not ck.startswith("model.llm.layers."):
        return "model." + ck[len("model.llm."):] if ck.startswith("model.llm.") else ck
    rest = ck[len("model.llm.layers."):]
    lay, tail = rest.split(".", 1)
    pre = f"model.layers.{lay}."
    for src, dst in (
        ("attn.wq_du", "self_attn.q_proj.linear"),
        ("attn.wk_dv", "self_attn.k_proj.linear"),
        ("attn.wv_dv", "self_attn.v_proj.linear"),
        ("attn.wo_ud", "self_attn.o_proj.linear"),
        ("attn.gate_attn", "self_attn.o_proj.gate_proj"),
        ("attn.attn_sink_proj", "self_attn.sink_proj"),
        ("attn.k_sconv", "self_attn.k_proj.sconv"),
        ("attn.v_sconv", "self_attn.v_proj.sconv"),
        ("attn.rel_logits_proj", "self_attn.relative_position_bias"),
        ("attn.wr_du", "self_attn.relative_position_bias.linear"),
        ("attn.q_l2_clip", "self_attn.q_proj.norm"),
        ("attn.rel_l2_clip", "self_attn.relative_position_bias.norm"),
        ("attn_sconv", "post_attention_convolution"),
        ("attn_norm", "input_layernorm"),
        ("mlp_norm", "post_attention_layernorm"),
        ("mlp_sconv", "post_mlp_convolution"),
        ("mlp.gate.bias", "mlp.gate.e_score_correction_bias"),
        ("q_input_norm", "q_input_layernorm"),
        ("k_input_norm", "k_input_layernorm"),
        ("v_input_norm", "v_input_layernorm"),
        ("controllers.attn", "q_message_gate"),
        ("controllers.k", "k_message_gate"),
        ("controllers.v", "v_message_gate"),
        ("controllers.mlp", "mlp_message_gate"),
    ):
        if tail == src or tail.startswith(src + "."):
            tail = dst + tail[len(src):]
            break
    tail = tail.replace(".down_weight", ".down_proj.weight")
    tail = tail.replace(".gain_weight", ".message_gate_proj.weight")
    tail = tail.replace(".forget_weight", ".forget_gate_proj.weight")
    if tail.endswith(".sconv.weight"):
        tail = tail[: -len(".weight")] + ".conv1d.weight"
    elif tail.endswith(".sconv.static_w"):
        tail = tail[: -len(".static_w")] + ".static_weight"
    elif tail.endswith(".sconv.weight_proj"):
        tail = tail[: -len(".weight_proj")] + ".weight_proj.weight"
    if tail.endswith(".weight_proj"):
        pass
    if tail.startswith("post_attention_convolution.weight"):
        tail = "post_attention_convolution.conv1d.weight"
    if tail.startswith("post_mlp_convolution.weight"):
        tail = "post_mlp_convolution.conv1d.weight"
    return pre + tail


# ---------------------------------------------------------------------------
class Store:
    """Safetensors reader with dequantization, keyed by HF names."""

    def __init__(self, path):
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.hdr = json.loads(f.read(n))
        self.base = 8 + n
        self.f = open(path, "rb")
        self.raw = {}
        self.t = {}

    def _raw(self, ck):
        if ck in self.raw:
            return self.raw[ck]
        info = self.hdr[ck]
        s, e = info["data_offsets"]
        self.f.seek(self.base + s)
        buf = bytearray(self.f.read(e - s))
        dt = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8, "F8_E4M3": torch.uint8}[info["dtype"]]
        x = torch.frombuffer(buf, dtype=dt).view(info["shape"])
        self.raw[ck] = x
        return x

    def has(self, hfname):
        return hfname in self.hdr

    def experts(self, layer, which):
        p = f"model.llm.layers.{layer}.mlp.experts.{which}_weight"
        w, sc = self._raw(p), self._raw(p + "_scale")
        amax = self._raw(p + "_amax") if (p + "_amax") in self.hdr else None
        E, rows = w.shape[0], w.shape[1]
        cols = w.shape[2] * 2 if amax is not None else w.shape[2]
        out = torch.empty(E, rows, cols, dtype=BF16)
        factor = (amax.float() / self._raw(p + "_outer_scale_denominator").float()).view(E) if amax is not None else None
        for start in range(0, E, 8):
            sl = slice(start, start + 8)
            if amax is not None:
                scale = E4M3[sc[sl].long()].view(-1, rows, cols // 16)
                codes = w[sl].long()
                vals = torch.empty(8, rows, cols, dtype=F32)
                vals[..., 0::2] = E2M1[codes & 0xF]
                vals[..., 1::2] = E2M1[codes >> 4]
                vals = (vals.view(8, rows, cols // 16, 16) * scale[..., None] * factor[sl].view(-1, 1, 1, 1)).reshape(8, rows, cols)
            else:
                scale = torch.exp2(sc[sl].float() - 127.0)
                vals = (E4M3[w[sl].long()].view(8, rows, cols // 32, 32) * scale[..., None]).reshape(8, rows, cols)
            out[sl] = vals.to(BF16)
        if which == "w13":
            out = out.view(E, rows // 2, 2, cols).transpose(1, 2).reshape(E, rows, -1).contiguous()
        return out

    def query(self, hfname, dtype=F32):
        """Tensor by HF name; dequantized experts handled separately."""
        key = (hfname, dtype)
        if key in self.t:
            return self.t[key]
        raise KeyError(hfname)


def _load_model_weights(path, device="cpu"):
    """Returns (getter, expert getter) with HF names; memory-heavy."""
    st = Store(path)
    cache = {}
    deq = {}
    rev = {}
    for cand in st.hdr:
        if cand.startswith("model.visual.") or ".mlp.experts." in cand:
            continue
        rev[hf_name(cand)] = cand

    def get(name, dtype=BF16):
        k = (name, dtype)
        if k in cache:
            return cache[k]
        if name in ("model.llm.middle_cycle_cross_pass_queries", "model.llm.message_input.query"):
            q1 = st._raw("model.llm.middle_cycle_cross_pass_queries")
            q2 = st._raw("model.llm.middle_cycle_cross_pass_kv_queries")
            q1 = q1.unflatten(0, (-1, 2))
            q2 = q2.unflatten(0, (-1, 2))
            merged = torch.cat([q1[:, :1], q2, q1[:, 1:]], dim=1)
            cache[("model.llm.message_input.query", F32)] = merged.float().to(device)
            return cache[(name, dtype)]
        ck = rev.get(name)
        if ck is None:
            raise KeyError(f"no checkpoint key for {name}")
        x = st._raw(ck).to(device=device, dtype=dtype)
        cache[k] = x
        return x

    def ex(layer, which):
        k = (layer, which)
        if k not in deq:
            deq[k] = st.experts(layer, which).to(device)
        return deq[k]

    return get, ex, st


def rmsnorm(x, w, eps=EPS):
    xf = x.float()
    v = xf.pow(2).mean(-1, keepdim=True)
    return (w.float() * (xf * torch.rsqrt(v + eps))).to(BF16)


def unweighted_rms(x, eps=EPS):
    v = x.pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(v + eps)


def l2_clip(x, thr):
    n = x.norm(dim=-1, keepdim=True)
    return x * (thr / (n + 1e-6)).clamp(max=1.0)


def log_scale(x, pos, dtype):
    sc = 1.0 + LOG_ALPHA * torch.log(((pos + 1).float() / LOG_FLOOR).clamp(min=1.0))
    return (x.float() * sc[..., None, None]).to(dtype)


def conv1d_causal(x, w):  # x (B,S,C) fp32, w (C,1,K)
    K = w.shape[-1]
    xp = F.pad(x.transpose(1, 2), (K - 1, 0))
    return F.conv1d(xp, w, groups=w.shape[0]).transpose(1, 2)


class Ref:
    def __init__(self, path, device="cpu"):
        self.device = device
        self.W, self.EXP, self.st = _load_model_weights(path, device)

    def block_residual(self, q, stacked):
        st = unweighted_rms(stacked)
        qq = q.view(-1, H).expand(*st.shape[:-2], -1, -1)
        logits = qq @ st.transpose(-1, -2) * (H**-0.5)
        return torch.softmax(logits, -1) @ st

    def message_gate(self, L, which, hidden, message):
        p = f"model.layers.{L}.{which}_message_gate."
        dn = self.W(p + "down_proj.weight", F32)
        fg = self.W(p + "forget_gate_proj.weight", F32)
        gn = self.W(p + "message_gate_proj.weight", F32)
        h = unweighted_rms(hidden.float())
        m = unweighted_rms(message.float())
        g = (torch.cat([h, m], -1).to(BF16) @ dn.T.to(BF16)).float()
        forget = torch.tanh(g @ fg.T)
        gain = torch.tanh(g @ gn.T)
        return (1 - forget) * hidden.float() + gain * message.float()

    def static_conv(self, x, w):
        y = conv1d_causal(x.float().unsqueeze(0), w.unsqueeze(1))[0]
        return ((y + x.float()) / math.sqrt(w.shape[-1] + 1)).to(BF16)

    def dyn_conv(self, x, weights):
        S, C = x.shape
        xf = x.float().view(1, S, NKV, D_HEAD)
        y = torch.zeros(S, NKV, D_HEAD, dtype=F32, device=x.device)
        for lag in range(4):
            if lag < S:
                y[lag:] += xf[0, : S - lag] * weights[lag:, ..., lag]
        y = y.reshape(S, C)
        return ((y + x.float()) / math.sqrt(9.0)).to(BF16)

    def attn(self, L, xq, xk, xv, pos):
        p = f"model.layers.{L}.self_attn."
        full = L in FULL_LAYERS
        S = xq.shape[0]
        q = (xq @ self.W(p + "q_proj.linear.weight").T).view(S, NH, D_HEAD)
        qs = self.W(p + "q_proj.norm.scale", F32)
        q = l2_clip(q.float() * qs, QK_CLIP)
        if full:
            q = log_scale(q.to(BF16), pos, BF16)
        q = q.to(BF16)

        k = xk @ self.W(p + "k_proj.linear.weight").T
        v = xv @ self.W(p + "v_proj.linear.weight").T
        if full:
            sp = self.W(p + "k_proj.sconv.static_weight", F32)  # (4,1024)
            wpk = self.W(p + "k_proj.sconv.weight_proj.weight")
            wdv = (xk @ wpk.T).float().view(S, NKV, 1, 4)
            k = self.dyn_conv(k, sp.T.view(NKV, D_HEAD, 4) + wdv)
            spv = self.W(p + "v_proj.sconv.static_weight", F32)
            wpv = self.W(p + "v_proj.sconv.weight_proj.weight")
            wdv = (xv @ wpv.T).float().view(S, NKV, 1, 4)
            v = self.dyn_conv(v, spv.T.view(NKV, D_HEAD, 4) + wdv)
        else:
            k = self.static_conv(k, self.W(p + "k_proj.sconv.conv1d.weight", F32)[:, 0, :])
            v = self.static_conv(v, self.W(p + "v_proj.sconv.conv1d.weight", F32)[:, 0, :])
        k = l2_clip(k.view(S, NKV, D_HEAD).float(), QK_CLIP).to(BF16)
        v = unweighted_rms(v.view(S, NKV, D_HEAD).float()).to(BF16)

        wr = self.W(p + "relative_position_bias.linear.weight")
        rs = (xq @ wr.T).view(S, NH, D_REL)
        rscale = self.W(p + "relative_position_bias.norm.scale", F32)
        rs = l2_clip(rs.float() * rscale, REL_CLIP)
        if full:
            rs = log_scale(rs.to(BF16), pos, BF16)
        proj = self.W(p + "relative_position_bias.proj", F32)
        rel_logits = (rs.to(BF16) @ proj.to(BF16)).float()  # (S,24,1024)
        d = pos[:, None] - pos[None, :]
        gi = d.clamp(0, REL_EXTENT - 1).expand(NH, -1, -1)
        pb = rel_logits.transpose(0, 1).gather(-1, gi)
        pb = pb.masked_fill((d < 0) | (d >= REL_EXTENT), 0.0)

        kk = k.transpose(0, 1).unsqueeze(0).repeat_interleave(NH // NKV, dim=1)
        vv = v.transpose(0, 1).unsqueeze(0).repeat_interleave(NH // NKV, dim=1)
        qq = q.transpose(0, 1).unsqueeze(0)
        logits = (qq @ kk.transpose(2, 3)) * (D_HEAD**-0.5)
        logits = logits + pb.to(BF16)
        i = torch.arange(S, device=pos.device)
        dist = i[:, None] - i[None, :]
        mask = (dist < 0) | (dist > (10**9 if full else SWA - 1))
        logits = logits.masked_fill(mask[None, None], torch.finfo(BF16).min)
        sink = (xq @ self.W(p + "sink_proj.weight").T).T.unsqueeze(0).unsqueeze(-1)
        comb = torch.cat([logits, sink], -1).float()
        attn = torch.softmax(comb, -1)[..., :-1].to(BF16)
        out = (attn @ vv).transpose(1, 2).reshape(S, NH * D_HEAD)
        gate = torch.sigmoid((xq @ self.W(p + "o_proj.gate_proj.weight").T).float())
        out = (out.float() * gate).to(BF16)
        return out @ self.W(p + "o_proj.linear.weight").T

    def moe(self, L, x):
        p = f"model.layers.{L}.mlp."
        S = x.shape[0]
        logits = x.float() @ self.W(p + "gate.weight", F32).T
        scores = torch.sigmoid(logits)
        idx = torch.topk(scores + self.W(p + "gate.e_score_correction_bias", F32), TOP_K, -1, sorted=False).indices
        w = scores.gather(1, idx)
        w = w / (w.sum(-1, keepdim=True) + 1e-20) * ROUTE_SCALE
        gu = self.EXP(L, "w13")
        dn = self.EXP(L, "w2")
        out = torch.zeros(S, H, dtype=F32, device=x.device)
        for e in range(N_EXPERTS):
            tok, kpos = torch.where(idx == e)
            if tok.numel() == 0:
                continue
            g = F.linear(x[tok], gu[e])
            g1, g2 = g.chunk(2, -1)
            act = (torch.tanh(g1.float() / GATE_SOFT) * GATE_SOFT * torch.sigmoid(g1.float())) * (
                torch.tanh(g2.float() / UP_SOFT) * UP_SOFT
            )
            y = F.linear(act.to(BF16), dn[e])
            out.index_add_(0, tok, y.float() * w[tok, kpos, None])
        return out.to(BF16)

    def layer(self, L, x, blocks, pos, messages=None):
        full = L in FULL_LAYERS
        p = f"model.layers.{L}."
        block_residual = x
        if L == 0:
            qh = x.float()
            kh = vh = None
        elif full:
            qin = self.W(p + "attention_input.query", F32).view(-1, H)
            o = self.block_residual(qin, torch.cat([blocks, x.float().unsqueeze(1)], 1))
            qh, kh, vh = o[:, 0], o[:, 1], o[:, 2]
        else:
            qh = self.block_residual(self.W(p + "attention_input.query", F32), torch.cat([blocks, x.float().unsqueeze(1)], 1))[:, 0]
            kh = vh = None
        if messages is not None:
            mq, mk, mv, mm = messages
            if full:
                qh = self.message_gate(L, "q", qh, mq)
                kh = self.message_gate(L, "k", kh, mk)
                vh = self.message_gate(L, "v", vh, mv)
            else:
                base = qh
                qh = self.message_gate(L, "q", base, mq)
                kh = self.message_gate(L, "k", base, mk)
                vh = self.message_gate(L, "v", base, mv)
        if full:
            xq = rmsnorm(qh, self.W(p + "q_input_layernorm.weight"))
            xk = rmsnorm(kh, self.W(p + "k_input_layernorm.weight"))
            xv = rmsnorm(vh, self.W(p + "v_input_layernorm.weight"))
        else:
            xq = xk = xv = rmsnorm(qh, self.W(p + "input_layernorm.weight"))
        a = self.attn(L, xq, xk, xv, pos)
        a = self.static_conv(a, self.W(p + "post_attention_convolution.conv1d.weight", F32)[:, 0, :])
        residual = a.float()
        if L % BLOCK == 0:
            blocks = torch.cat([blocks, block_residual.float().unsqueeze(1)], 1)
        else:
            residual = block_residual.float() + a.float()
        h = self.block_residual(
            self.W(p + "mlp_input.query", F32), torch.cat([blocks, residual.unsqueeze(1)], 1)
        )[:, 0]
        if messages is not None:
            h = self.message_gate(L, "mlp", h, mm)
        hn = rmsnorm(h, self.W(p + "post_attention_layernorm.weight"))
        m = self.moe(L, hn)
        m = self.static_conv(m, self.W(p + "post_mlp_convolution.conv1d.weight", F32)[:, 0, :])
        return (residual + m.float()).to(BF16), blocks

    def forward(self, ids):
        if not isinstance(ids, torch.Tensor):
            ids = torch.tensor(ids)
        S = len(ids)
        pos = torch.arange(S, device=self.device)
        ids = ids.to(self.device)
        x = rmsnorm(self.W("model.embed_tokens.weight")[ids], self.W("model.embed_tokens.embed_norm.weight"))
        blocks = torch.zeros(S, 0, H, device=self.device)
        hs = []
        for L in range(LOOP_START):
            x, blocks = self.layer(L, x, blocks, pos)
            hs.append(x)
        pre_x, pre_b = x, blocks
        n_pre = pre_b.shape[1]
        for L in range(LOOP_START, LOOP_END):
            x, blocks = self.layer(L, x, blocks, pos)
            hs.append(x)
        mq_all = self.W("model.llm.message_input.query", F32)
        for lp in range(1, LOOP_PASSES):
            prev_b = blocks[:, n_pre + 1 :]
            prev_x = x
            x, blocks = pre_x, pre_b
            stacked = torch.cat([prev_b, prev_x.float().unsqueeze(1)], 1)
            for li, L in enumerate(range(LOOP_START, LOOP_END)):
                msgs = self.block_residual(mq_all[li], stacked)
                x, blocks = self.layer(
                    L, x, blocks, pos, messages=(msgs[:, 0], msgs[:, 1], msgs[:, 2], msgs[:, 3])
                )
                hs.append(x)
        for L in range(LOOP_END, 24):
            x, blocks = self.layer(L, x, blocks, pos)
            hs.append(x)
        x = self.block_residual(
            self.W("model.final_input.query", F32), torch.cat([blocks, x.float().unsqueeze(1)], 1)
        )[:, 0]
        x = rmsnorm(x, self.W("model.norm.weight"))
        head = self.W("lm_head.weight")[:UNPADDED]
        logits = (x @ head.T).float()
        return (torch.tanh(logits / FINAL_SOFT) * FINAL_SOFT), hs


def greedy(model, ids, n):
    out, seq = [], list(ids)
    for _ in range(n):
        logits, _ = model.forward(torch.tensor(seq))
        out.append(int(logits[-1].argmax()))
        seq.append(out[-1])
    return out
