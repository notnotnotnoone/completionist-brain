"""Fast batched word-lab benchmark (transformers 5.x / torch 2.x, CUDA).

Exact same task and scoring as lab.py's Lab.predict:
  given context + typed prefix, constrained beam search over tokens starting at a
  word boundary, finished words scored with the probability the word ends there,
  normalised over the finished set, top-5 returned.

Speed comes only from engineering, not from changing the task:
  * contexts are prefilled once per target word and batched (not once per k)
  * the KV cache is expanded to beams and reordered in place on GPU
  * all beam expansions / top-k / masking are vectorised tensor ops

Output jsonl schema is identical to lab.py so analyze.py reads it unchanged.
"""
import gc
import json
import math
import os
import sys
import time
import traceback
from bisect import bisect_left

import torch

try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = "/content"
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import lab as oldlab  # noqa: E402

CTX_TOKENS = 64
BEAM = 12
STEPS = 4
KMAX = 4
TOPN = 5


def _logadd(a, b):
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


def _tok_strings(tok, n):
    toks = tok.convert_ids_to_tokens(list(range(n)))
    strs = []
    for t in toks:
        if isinstance(t, bytes):
            t = t.decode("utf-8", errors="replace")
        t = "" if t is None else t
        strs.append(t.replace("\u0120", " ").replace("\u2581", " ").replace("\u010a", "\n"))
    return strs


class FastLab:
    def __init__(self, name, device="cuda"):
        from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
        import inspect
        import transformers

        self.device = device
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        load_kwargs = dict(dtype=getattr(torch, os.environ.get("FASTLAB_DTYPE", "float16")), low_cpu_mem_usage=True)
        self.model = None
        load_errors = []
        cfg = None
        arch = None
        try:
            cfg = AutoConfig.from_pretrained(name, trust_remote_code=True)
            arch = (getattr(cfg, "architectures", None) or [None])[0]
        except Exception as e:
            load_errors.append(f"AutoConfig: {type(e).__name__}: {str(e)[:120]}")
        # If this is a multimodal wrapper config (e.g. Qwen3.5 base has model.language_model.*
        # plus model.visual.* weights), load with the architecture-named wrapper directly so
        # AutoModelForCausalLM doesn't silently mis-key its text-only class.
        if arch and hasattr(cfg, "text_config") and hasattr(transformers, arch):
            try:
                self.model = getattr(transformers, arch).from_pretrained(
                    name, use_safetensors=True, trust_remote_code=True, **load_kwargs
                )
            except Exception as e:
                load_errors.append(f"{arch}: {type(e).__name__}: {str(e)[:160]}")
        if self.model is None:
            # 1) standard causal LM path, safetensors then bin
            for use_sst in (True, False):
                try:
                    self.model = AutoModelForCausalLM.from_pretrained(
                        name, use_safetensors=use_sst, trust_remote_code=True, **load_kwargs
                    )
                    break
                except Exception as e:
                    load_errors.append(f"AutoModelForCausalLM(sst={use_sst}): {type(e).__name__}: {str(e)[:160]}")
        # 2) architecture-named fallback (e.g. Qwen3_5ForConditionalGeneration, multimodal wrappers)
        if self.model is None and arch and hasattr(transformers, arch):
            try:
                self.model = getattr(transformers, arch).from_pretrained(
                    name, use_safetensors=True, trust_remote_code=True, **load_kwargs
                )
            except Exception as e:
                load_errors.append(f"arch fallback: {type(e).__name__}: {str(e)[:160]}")
        # 3) generic multimodal wrapper fallbacks
        if self.model is None:
            for cname in ("AutoModelForImageTextToText", "AutoModelForVision2Seq"):
                cls = getattr(transformers, cname, None)
                if cls is None:
                    continue
                try:
                    self.model = cls.from_pretrained(name, trust_remote_code=True, **load_kwargs)
                    break
                except Exception as e:
                    load_errors.append(f"{cname}: {type(e).__name__}: {str(e)[:160]}")
        if self.model is None:
            raise RuntimeError("; ".join(load_errors))
        self.model = self.model.to(device).eval()
        self.params = sum(p.numel() for p in self.model.parameters())
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token or self.tok.unk_token
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = 0
        self.pad_id = int(self.tok.pad_token_id)

        emb = self.model.get_output_embeddings()
        if emb is None or not hasattr(emb, "weight"):
            emb = getattr(self.model, "lm_head", None)
            if emb is None:
                emb = getattr(getattr(self.model, "model", None), "lm_head", None)
        n = emb.weight.shape[0]
        self.vocab = n
        self.strs = _tok_strings(self.tok, n)
        special = set(self.tok.all_special_ids)
        pairs = sorted((s, i) for i, s in enumerate(self.strs) if s and i not in special)
        self.keys = [s for s, _ in pairs]
        self.sorted = pairs
        self.by_str = {}
        for s, i in pairs:
            self.by_str.setdefault(s, []).append(i)

        def alpha(s):
            return len(s) > 0 and all(c.isalpha() or c == "'" for c in s)

        self.cont_ids = torch.tensor(
            [i for i, s in enumerate(self.strs) if s and i not in special and alpha(s)],
            device=self.device, dtype=torch.long,
        )
        bmask = torch.zeros(n, dtype=torch.bool, device=self.device)
        for i, s in enumerate(self.strs):
            if (i in special and i == self.tok.eos_token_id) or (s and not alpha(s[:1]) and s[:1] != "'"):
                bmask[i] = True
        self.bmask = bmask
        self.bmask_idx = torch.nonzero(bmask, as_tuple=False).squeeze(-1)
        self.nbmask_idx = torch.nonzero(~bmask, as_tuple=False).squeeze(-1)
        self.use_boundary_subset = len(self.bmask_idx) <= len(self.nbmask_idx)
        self._allowed = {}
        self.bos = self.tok.bos_token_id if getattr(self.tok, "add_bos_token", False) else None
        # Some new tokenizers (e.g. LFM2) add BOS in their post-processor even though the
        # legacy add_bos_token attribute is absent. Detect that from the tokenizer itself.
        try:
            if self.tok.bos_token_id is not None:
                d = self.tok("hello", add_special_tokens=True)["input_ids"]
                ns = self.tok("hello", add_special_tokens=False)["input_ids"]
                if d and d[0] == self.tok.bos_token_id and (not ns or ns[0] != self.tok.bos_token_id):
                    self.bos = self.tok.bos_token_id
        except Exception:
            pass

        params = inspect.signature(self.model.forward).parameters
        self.cache_kw = "cache" if "cache" in params else "past_key_values"

    def allowed(self, remaining):
        if not remaining:
            return self.cont_ids
        hit = self._allowed.get(remaining)
        if hit is not None:
            return hit
        ids = []
        lo = bisect_left(self.keys, remaining)
        hi = bisect_left(self.keys, remaining + "\U0010ffff", lo)
        for j in range(lo, hi):
            s, i = self.sorted[j]
            tail = s[len(remaining):]
            if all(c.isalpha() or c == "'" for c in tail):
                ids.append(i)
        for L in range(1, len(remaining)):
            ids += self.by_str.get(remaining[:L], [])
        seen = set()
        uniq = []
        for i in ids:
            if i not in seen:
                seen.add(i)
                uniq.append(i)
        out = torch.tensor(uniq, device=self.device, dtype=torch.long) if uniq else None
        if len(self._allowed) < 20000:
            self._allowed[remaining] = out
        return out

    def encode_ctx(self, text):
        ids = self.tok(text, add_special_tokens=False)["input_ids"][-CTX_TOKENS:]
        if self.bos is not None:
            ids = [self.bos] + ids
        return ids

    def _forward(self, input_ids, attn_mask, position_ids, cache):
        kwargs = {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "position_ids": position_ids,
            "use_cache": True,
        }
        if cache is not None:
            kwargs[self.cache_kw] = cache
        out = self.model(**kwargs)
        new_cache = None
        try:
            new_cache = out.cache
        except Exception:
            pass
        if new_cache is None:
            try:
                new_cache = out.past_key_values
            except Exception:
                pass
        logits = out.logits
        if logits is None:
            logits = out.logits  # will raise clearly
        return logits, new_cache

    def _kv_bytes_per_row(self, length):
        return 1e9  # conservative default until measured

    def _chunk_targets(self, ctx_len_max):
        return 16

    def _cache_bytes(self, cache):
        def tensors(obj, seen, depth=0):
            if depth > 4 or obj is None:
                return 0
            if isinstance(obj, torch.Tensor):
                return obj.numel() * obj.element_size()
            oid = id(obj)
            if oid in seen:
                return 0
            seen.add(oid)
            total = 0
            if isinstance(obj, dict):
                for v in obj.values():
                    total += tensors(v, seen, depth + 1)
            elif isinstance(obj, (list, tuple)):
                for v in obj:
                    total += tensors(v, seen, depth + 1)
            elif hasattr(obj, "__dict__"):
                for v in vars(obj).values():
                    total += tensors(v, seen, depth + 1)
            return total
        layers = getattr(cache, "layers", None)
        if layers is not None:
            return sum(tensors(getattr(l, "__dict__", l), set(), 0) for l in layers)
        return tensors(cache, set(), 0)

    def _cache_layers(self, cache):
        return list(getattr(cache, "layers", []) or [])

    def _has_recurrent_layers(self, cache):
        layers = self._cache_layers(cache)
        if layers and any(not hasattr(l, "keys") for l in layers):
            return True
        cfg = getattr(self.model.config, "text_config", self.model.config)
        lts = getattr(cfg, "layer_types", None) or []
        if any(t in ("linear_attention", "mamba", "mamba2") for t in lts):
            return True
        mt = str(getattr(cfg, "model_type", "")).lower()
        return mt in ("lfm2", "granite_moehybrid", "falcon_h1", "qwen3_5_text", "qwen3_5", "mamba", "mamba2")

    def _reorder_cache(self, cache, index, old_bs):
        """Reorder/select cache rows, with a generic tensor-field fallback for hybrid caches."""
        if not getattr(self, "needs_unpadded_prefill", False):
            try:
                cache.reorder_cache(index)
                return cache
            except Exception:
                pass

        def walk(obj, seen):
            oid = id(obj)
            if oid in seen:
                return obj
            seen.add(oid)
            if isinstance(obj, torch.Tensor):
                if obj.dim() >= 2 and obj.is_floating_point() and obj.shape[0] == old_bs:
                    return obj.index_select(0, index)
                return obj
            if isinstance(obj, dict):
                for k in list(obj.keys()):
                    nv = walk(obj[k], seen)
                    if nv is not obj[k]:
                        obj[k] = nv
                return obj
            if isinstance(obj, list):
                for i in range(len(obj)):
                    nv = walk(obj[i], seen)
                    if nv is not obj[i]:
                        obj[i] = nv
                return obj
            if hasattr(obj, "__dict__") and obj.__class__.__module__.startswith("transformers"):
                for k, v in list(vars(obj).items()):
                    nv = walk(v, seen)
                    if nv is not v:
                        setattr(obj, k, nv)
                return obj
            return obj

        for layer in self._cache_layers(cache):
            walk(layer, set())
        return cache

    @torch.no_grad()
    def benchmark(self, targets, debug_capture=False):
        self.debug = []
        encoded = [self.encode_ctx(t["ctx"]) for t in targets]
        max_len = max(len(e) for e in encoded)
        # Probe: measure cache bytes per row and detect recurrent/linear-attention caches.
        needs_unpadded = False
        try:
            first = encoded[0]
            probe = torch.tensor([first, first], dtype=torch.long, device=self.device)
            pT = probe.shape[1]
            pmask = torch.ones((2, pT), dtype=torch.long, device=self.device)
            ppos = torch.arange(pT, device=self.device).unsqueeze(0).expand(2, -1)
            _, pcache = self._forward(probe, pmask, ppos, None)
            torch.cuda.synchronize()
            needs_unpadded = self._has_recurrent_layers(pcache)
            self.needs_unpadded_prefill = needs_unpadded
            per_row = self._cache_bytes(pcache) / 2.0
            per_row = per_row * (max_len + 6) / max(1, pT)
            del pcache
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            extra_per_row = self.vocab * 14.0
            budget = 8.5e9
            chunk_n = max(1, min(64, int(budget / max(1.0, (per_row + extra_per_row) * 5 * BEAM))))
        except Exception:
            chunk_n = 16

        if needs_unpadded:
            # Recurrent/conv cache layers cannot be left-padded safely: group by exact length,
            # no pad tokens ever enter the state.
            from collections import defaultdict
            groups = defaultdict(list)
            for ti, seq in enumerate(encoded):
                groups[len(seq)].append(ti)
            chunks = []
            for L in sorted(groups, reverse=True):
                tis = groups[L]
                for s in range(0, len(tis), chunk_n):
                    chunks.append(tis[s:s + chunk_n])
        else:
            chunks = [list(range(s, min(s + chunk_n, len(targets)))) for s in range(0, len(targets), chunk_n)]

        results = {}
        ev_prefill, ev_decode, ev_beam = [], [], []

        def ev_start():
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            return e

        def ev_stop(e, bucket):
            e2 = torch.cuda.Event(enable_timing=True)
            e2.record()
            bucket.append((e, e2))

        torch.cuda.synchronize()
        t_total0 = time.perf_counter()

        for chunk_tis in chunks:
            B = len(chunk_tis)
            ctx_lens = [len(encoded[ti]) for ti in chunk_tis]
            T = max(ctx_lens)
            if needs_unpadded:
                ids = torch.tensor([encoded[ti] for ti in chunk_tis], dtype=torch.long, device=self.device)
                mask = torch.ones((B, T), dtype=torch.long, device=self.device)
            else:
                ids = torch.full((B, T), self.pad_id, dtype=torch.long, device=self.device)
                mask = torch.zeros((B, T), dtype=torch.long, device=self.device)
                for r, ti in enumerate(chunk_tis):
                    seq = encoded[ti]
                    ids[r, T - len(seq):] = torch.tensor(seq, dtype=torch.long, device=self.device)
                    mask[r, T - len(seq):] = 1
            pos = (mask.cumsum(-1) - 1).clamp(min=0)
            e = ev_start()
            logits0, cache = self._forward(ids, mask, pos, None)
            ev_stop(e, ev_prefill)
            if debug_capture:
                self.debug.append({"kind": "prefill", "chunk_tis": list(chunk_tis),
                                   "logits": logits0[:, -1, :].float().cpu().clone()})

            Q = sum(min(KMAX, len(targets[ti]["word"]) - 1) + 1 for ti in chunk_tis)
            rows = Q * BEAM
            ctx_rep_index = []
            q_specs = []
            for r, ti in enumerate(chunk_tis):
                w = targets[ti]["word"]
                nk = min(KMAX, len(w) - 1) + 1
                ctx_rep_index.extend([r] * (nk * BEAM))
                for k in range(nk):
                    q_specs.append((r, k))
            ctx_rep_index = torch.tensor(ctx_rep_index, dtype=torch.long, device=self.device)
            e = ev_start()
            self._reorder_cache(cache, ctx_rep_index, B)
            ctx_mask_rep = mask[ctx_rep_index]
            lp0 = torch.log_softmax(logits0[:, -1, :].float(), dim=-1)
            ev_stop(e, ev_beam)
            q_rem = []
            for r, k in q_specs:
                q_rem.append(" " + targets[chunk_tis[r]]["word"][:k])

            cand_tok = torch.zeros((Q, BEAM), dtype=torch.long, device=self.device)
            cand_score = torch.full((Q, BEAM), -1e9, dtype=torch.float32, device=self.device)
            active = torch.zeros((Q, BEAM), dtype=torch.bool, device=self.device)
            for qi in range(Q):
                ti_local = q_specs[qi][0]
                rem = q_rem[qi]
                allow = self.allowed(rem)
                if allow is None or len(allow) == 0:
                    continue
                e = ev_start()
                vals = lp0[ti_local, allow]
                kk = min(BEAM, len(allow))
                topv, topi = torch.topk(vals, kk)
                cand_score[qi, :kk] = topv
                cand_tok[qi, :kk] = allow[topi]
                active[qi, :kk] = True
                ev_stop(e, ev_beam)

            scores = cand_score.reshape(rows)
            active_r = active.reshape(rows)
            cur_tokens = cand_tok.reshape(rows)
            ctoks = cur_tokens.tolist()
            texts, rems = [], []
            for q in range(Q):
                rem = q_rem[q]
                for b in range(BEAM):
                    tid = ctoks[q * BEAM + b]
                    s = self.strs[tid] if tid < len(self.strs) else ""
                    texts.append(s)
                    rems.append("" if s.startswith(rem) else rem[len(s):])
            pending = [{} for _ in range(Q)]

            first_mask = torch.cat([ctx_mask_rep, torch.ones((rows, 1), dtype=torch.long, device=self.device)], dim=1)
            first_pos = ctx_mask_rep.sum(-1, keepdim=True).to(self.device)
            e = ev_start()
            logits_cur, cache = self._forward(
                cur_tokens.clamp(min=0, max=self.vocab - 1).unsqueeze(1), first_mask, first_pos, cache
            )
            ev_stop(e, ev_decode)
            logits_cur = logits_cur[:, -1, :]
            if debug_capture:
                self.debug.append({"kind": "decode1", "chunk_tis": list(chunk_tis),
                                   "q_specs": list(q_specs), "tokens": cur_tokens.cpu().clone(),
                                   "logits": logits_cur.float().cpu().clone()})
            attn_mask = first_mask

            def record_finished(logits_f, lse, sc, texts_l, rems_l, act):
                e = ev_start()
                if self.use_boundary_subset:
                    pbl_t = torch.logsumexp(logits_f[:, self.bmask_idx], dim=-1) - lse.squeeze(-1)
                else:
                    pnb = torch.logsumexp(logits_f[:, self.nbmask_idx], dim=-1) - lse.squeeze(-1)
                    pnb = torch.clamp(pnb, max=-1e-6)
                    pbl_t = torch.log(-torch.expm1(pnb))
                ev_stop(e, ev_beam)
                pbl = pbl_t.tolist()
                sc_l = sc.tolist()
                act_l = act.tolist()
                for i in range(rows):
                    if act_l[i] and rems_l[i] == "":
                        txt = texts_l[i].strip()
                        if txt:
                            w = txt.lower()
                            sv = sc_l[i] + pbl[i]
                            d = pending[i // BEAM]
                            old = d.get(w)
                            d[w] = sv if old is None else _logadd(old, sv)

            for step_idx in range(1, STEPS + 1):
                logits_f = logits_cur.float()
                e = ev_start()
                lse = torch.logsumexp(logits_f, dim=-1, keepdim=True)
                ev_stop(e, ev_beam)
                record_finished(logits_f, lse, scores, texts, rems, active_r)
                if step_idx == STEPS:
                    break

                cand_sc = torch.full((rows, BEAM), -1e9, dtype=torch.float32, device=self.device)
                cand_tk = torch.zeros((rows, BEAM), dtype=torch.long, device=self.device)
                act_list = active_r.tolist()
                free_idx = [i for i in range(rows) if act_list[i] and rems[i] == ""]
                if free_idx:
                    fi = torch.tensor(free_idx, dtype=torch.long, device=self.device)
                    K = min(BEAM, len(self.cont_ids))
                    e = ev_start()
                    raw = logits_f.index_select(0, fi).index_select(1, self.cont_ids)
                    vals, ind = torch.topk(raw, K, dim=-1)
                    vals = vals - lse[fi]
                    cand_sc[fi, :K] = vals
                    cand_tk[fi, :K] = self.cont_ids[ind]
                    del raw
                    ev_stop(e, ev_beam)
                groups = {}
                for i in range(rows):
                    if act_list[i] and rems[i] != "":
                        groups.setdefault(rems[i], []).append(i)
                for rem, idxs in groups.items():
                    allow = self.allowed(rem)
                    if allow is None or len(allow) == 0:
                        continue
                    ii = torch.tensor(idxs, dtype=torch.long, device=self.device)
                    K = min(BEAM, len(allow))
                    e = ev_start()
                    raw = logits_f.index_select(0, ii).index_select(1, allow)
                    vals, ind = torch.topk(raw, K, dim=-1)
                    vals = vals - lse[ii]
                    cand_sc[ii, :K] = vals
                    cand_tk[ii, :K] = allow[ind]
                    del raw
                    ev_stop(e, ev_beam)

                e = ev_start()
                total = (scores[:, None] + cand_sc).reshape(Q, BEAM * BEAM)
                topv, topi = torch.topk(total, BEAM, dim=-1)
                parent_in_q = topi // BEAM
                cand_off = topi % BEAM
                q_idx = torch.arange(Q, device=self.device)[:, None]
                parent_row = (q_idx * BEAM + parent_in_q).reshape(-1)
                sel_tok = cand_tk[parent_row, cand_off.reshape(-1)]
                sel_score = topv.reshape(-1)
                sel_act = sel_score > -1e8
                ev_stop(e, ev_beam)

                pr_list = parent_row.tolist()
                tk_list = sel_tok.tolist()
                act_new_list = sel_act.tolist()
                new_texts, new_rems = [], []
                for j in range(rows):
                    p = pr_list[j]
                    ptext = texts[p]
                    prem = rems[p]
                    tid = tk_list[j]
                    if act_new_list[j] and tid < len(self.strs):
                        s = self.strs[tid]
                    else:
                        s = ""
                    new_texts.append(ptext + s)
                    if not act_new_list[j]:
                        new_rems.append(prem)
                    elif prem and s.startswith(prem):
                        new_rems.append("")
                    else:
                        new_rems.append(prem[len(s):] if prem else "")

                e = ev_start()
                self._reorder_cache(cache, parent_row, rows)
                mask_cur = attn_mask[parent_row]
                pos_new = mask_cur.sum(-1, keepdim=True).to(self.device)
                attn_mask_new = torch.cat(
                    [mask_cur, torch.ones((rows, 1), dtype=torch.long, device=self.device)], dim=1
                )
                tok_in = sel_tok.clamp(min=0, max=self.vocab - 1).unsqueeze(1)
                ev_stop(e, ev_beam)
                e = ev_start()
                logits_new, cache = self._forward(tok_in, attn_mask_new, pos_new, cache)
                ev_stop(e, ev_decode)
                logits_cur = logits_new[:, -1, :]
                scores = sel_score
                texts = new_texts
                rems = new_rems
                active_r = sel_act
                attn_mask = attn_mask_new
                cur_tokens = sel_tok

            for qi in range(Q):
                r, k = q_specs[qi]
                ti = chunk_tis[r]
                t = targets[ti]
                pl = t["word"][:k].lower()
                fin = pending[qi]
                fin = {w: v for w, v in fin.items() if w.startswith(pl) and w != pl}
                total_p = sum(math.exp(v) for v in fin.values()) or 1e-30
                ranked = sorted(fin.items(), key=lambda kv: -kv[1])[:TOPN]
                preds = [(w, round(math.exp(v) / total_p, 4), round(math.exp(v), 5)) for w, v in ranked]
                results[(ti, k)] = {
                    "type": "q", "model": self.name, "set": t["set"], "word": t["word"], "k": k,
                    "ms": 0.0, "preds": preds,
                }

        torch.cuda.synchronize()
        wall_total = time.perf_counter() - t_total0
        for rec in results.values():
            rec["ms"] = round(wall_total * 1000 / max(1, len(results)), 3)

        def ev_sum(evs):
            return sum(a.elapsed_time(b) for a, b in evs) / 1000.0

        gpu_prefill = ev_sum(ev_prefill)
        gpu_decode = ev_sum(ev_decode)
        gpu_beam = ev_sum(ev_beam)
        gpu_total = gpu_prefill + gpu_decode + gpu_beam
        timing = {
            "model": self.name, "params": self.params,
            "wall_s": wall_total,
            "gpu_prefill_s": gpu_prefill,
            "gpu_decode_s": gpu_decode,
            "gpu_beam_s": gpu_beam,
            "gpu_total_s": gpu_total,
            "python_overhead_s": wall_total - gpu_total,
            "chunks": len(ev_prefill),
            "chunk_targets": chunk_n,
            "queries": len(results),
            "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
        }
        return results, timing


def run_one(name, targets, out_dir, timing_path):
    t0 = time.perf_counter()
    stats = {"model": name}
    try:
        t_load0 = time.perf_counter()
        lab = FastLab(name)
        stats["load_s"] = time.perf_counter() - t_load0
        torch.cuda.reset_peak_memory_stats()
        res, timing = lab.benchmark(targets)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, name.replace("/", "__") + ".jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"model": name, "params": lab.params, "type": "meta"}) + "\n")
            for ti in range(len(targets)):
                for k in range(0, min(KMAX, len(targets[ti]["word"]) - 1) + 1):
                    f.write(json.dumps(res[(ti, k)], ensure_ascii=False) + "\n")
        timing["load_s"] = stats["load_s"]
        timing["total_s"] = time.perf_counter() - t0
        stats.update(timing)
        stats["ok"] = True
        del lab
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as e:
        stats["ok"] = False
        stats["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        stats["trace"] = traceback.format_exc()[-1500:]
        print("FAIL", name, stats["error"], flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    return stats
