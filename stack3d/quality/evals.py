"""Step 7 evaluations: prefill -> flip the stored KV cache -> continue through it (transformers, eager attention).

nll   WikiText-103 test, tokenized once and cut into consecutive windows of <bos> + (context + cont - 1) tokens.
      The first `context` tokens are prefilled, the cache is flipped, and the next `cont` tokens are fed through it;
      per item: mean NLL (nats) of the cont tokens. The first of them is predicted by the prefill pass (before the
      flip), the other cont - 1 through the flipped cache.
mmlu  MMLU test, a fixed random subset, 5-shot from the dev questions of the same subject. The few-shot examples
      and the question are prefilled, the cache is flipped, then 'Answer:' is fed through it and the four letters
      are compared at its last position. Per item: 1 if the right letter is the most likely (NaN if any logit is
      NaN; the summary counts it as wrong), and 'mmlu_nll' = -log P(right letter | the four letters).
"""
import json
import os
import random
import time
import warnings

import numpy as np
import torch

import kv_faults as kf

LETTERS = ('A', 'B', 'C', 'D')


class Evaluator:
    def __init__(self, model, data, n_windows=40, n_mmlu=500, context=6144, cont=512, attn='eager', limit=0, device='cuda'):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        warnings.filterwarnings('ignore', category=FutureWarning)
        self.model_name, self.data, self.context, self.cont, self.attn = model, data, context, cont, attn
        t0 = time.time()
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, attn_implementation=attn).to(device).eval()
        self.device = device
        self.classes = kf.layer_classes(self.model.config)
        self.windows = self._windows(n_windows if not limit else min(n_windows, limit))
        self.mmlu = self._mmlu(n_mmlu if not limit else min(n_mmlu, limit))
        self.letter_ids = [self.tok.encode(' ' + x, add_special_tokens=False)[-1] for x in LETTERS]
        print('evaluator: %s (%s attention) loaded in %.0f s; %d windows of %d+%d tokens, %d MMLU questions; layers %s'
              % (model, attn, time.time() - t0, len(self.windows), context, cont, len(self.mmlu),
                 ''.join('L' if c == 'local_kv' else 'G' for c in self.classes)), flush=True)

    # ------------------------------------------------------------------------------------------ data
    def _windows(self, n):
        with open(os.path.join(self.data, 'wikitext103_test.txt')) as f:
            ids = self.tok(f.read(), add_special_tokens=False)['input_ids']
        L = self.context + self.cont - 1
        out = [[self.tok.bos_token_id] + ids[i:i + L] for i in range(0, len(ids) - L + 1, L)]
        if len(out) < n:
            raise SystemExit('only %d windows of %d tokens in WikiText-103 test' % (len(out), L + 1))
        return [torch.tensor(w, device='cpu') for w in out[:n]]

    def _mmlu(self, n):
        def load(name):
            with open(os.path.join(self.data, name)) as f:
                return [json.loads(x) for x in f]
        test, dev = load('mmlu_test.jsonl'), load('mmlu_dev.jsonl')
        shots = {}
        for r in dev:
            shots.setdefault(r['subject'], []).append(r)
        pick = random.Random(0).sample(range(len(test)), n)
        items = []
        for i in pick:
            r = test[i]; sub = r['subject']
            head = 'The following are multiple choice questions (with answers) about %s.\n\n' % sub.replace('_', ' ')
            body = ''.join(self._q(s) + ' %s\n\n' % LETTERS[s['answer']] for s in shots[sub][:5])
            pre = self.tok(head + body + self._q(r, answer=False), add_special_tokens=True, return_tensors='pt')['input_ids'][0]
            tail = self.tok('Answer:', add_special_tokens=False, return_tensors='pt')['input_ids'][0]
            items.append((pre, tail, r['answer'], i))
        return items

    @staticmethod
    def _q(r, answer=True):
        s = r['question'].strip() + '\n' + ''.join('%s. %s\n' % (l, c) for l, c in zip(LETTERS, r['choices']))
        return s + 'Answer:' if answer else s

    # ------------------------------------------------------------------------------------------ scoring
    @torch.no_grad()
    def _prefill(self, ids):
        out = self.model(ids[None].to(self.device), use_cache=True)
        return out.logits[0, -1].float(), out.past_key_values

    @torch.no_grad()
    def _continue(self, ids, cache):
        return self.model(ids[None].to(self.device), past_key_values=cache, use_cache=True).logits[0].float()

    def _nll_item(self, i, rates, seed):
        w = self.windows[i]
        last, cache = self._prefill(w[:self.context])
        st = kf.flip_cache(cache, self.classes, rates, seed, i)
        logits = torch.cat([last[None], self._continue(w[self.context:-1], cache)])
        tgt = w[self.context:].to(self.device)
        nll = -torch.log_softmax(logits, -1).gather(1, tgt[:, None])[:, 0]
        return float(nll.mean().item()), st

    def _mmlu_item(self, i, rates, seed):
        pre, tail, ans, qid = self.mmlu[i]
        _, cache = self._prefill(pre)
        st = kf.flip_cache(cache, self.classes, rates, seed, 100000 + qid)
        lg = self._continue(tail, cache)[-1, self.letter_ids]
        if not torch.isfinite(lg).all():
            return float('nan'), float('nan'), st          # counted as wrong by quality_grid.NAN_AS, and as a NaN item
        lp = torch.log_softmax(lg, -1)
        return float(int(lg.argmax().item()) == ans), float(-lp[ans].item()), st

    def score(self, metric, rates, seed):
        """{name: per-item values}, per-class flip counts summed over items."""
        tot = {c: {'bits': 0, 'flipped': 0, 'nonfinite': 0} for c in kf.CLASSES}

        def add(st):
            for c in kf.CLASSES:
                for k in tot[c]:
                    tot[c][k] += st[c][k]
        if metric == 'nll':
            v = []
            for i in range(len(self.windows)):
                x, st = self._nll_item(i, rates, seed); v.append(x); add(st)
            return {'nll': np.array(v)}, tot
        if metric == 'mmlu':
            acc, nll = [], []
            for i in range(len(self.mmlu)):
                a, n, st = self._mmlu_item(i, rates, seed); acc.append(a); nll.append(n); add(st)
            return {'mmlu': np.array(acc), 'mmlu_nll': np.array(nll)}, tot
        raise ValueError('unknown metric %s' % metric)

    # ------------------------------------------------------------------------------------------ checks
    @torch.no_grad()
    def check(self):
        """1. p = 0 through the cache == one forward pass; 2. the no-flip score repeats exactly; 3. flips land where and
        as often as reported, for a sparse and a dense rate; 4. a larger rate flips a superset of bits."""
        w = self.windows[0]
        full = self.model(w[None].to(self.device)).logits[0, self.context - 1:-1].float()
        tgt = w[self.context:].to(self.device)
        nll_full = float(-torch.log_softmax(full, -1).gather(1, tgt[:, None]).mean().item())
        zero = {c: 0.0 for c in kf.CLASSES}
        nll_c, _ = self._nll_item(0, zero, 0)
        nll_c2, _ = self._nll_item(0, zero, 0)
        print('1. NLL one pass %.6f, through the cache %.6f (diff %.2e)' % (nll_full, nll_c, abs(nll_full - nll_c)))
        print('2. no-flip repeat %.6f vs %.6f: %s' % (nll_c, nll_c2, 'identical' if nll_c == nll_c2 else 'DIFFERENT'))
        ok = abs(nll_full - nll_c) < 0.01 and nll_c == nll_c2
        sets = {}
        for p in (3e-6, 1e-3, 3e-3):
            _, cache = self._prefill(w[:self.context])
            before = [t.clone() for _, _, t in kf.cache_tensors(cache)]
            st = kf.flip_cache(cache, self.classes, {'local_kv': p, 'global_kv': p / 3}, 5, 0)
            after = [t for _, _, t in kf.cache_tensors(cache)]
            diff = sum(kf.count_bit_differences(a, b) for a, b in zip(before, after))
            rep = sum(st[c]['flipped'] for c in kf.CLASSES)
            exp = sum(st[c]['bits'] * r for c, r in (('local_kv', p), ('global_kv', p / 3)))
            print('3. p_local %.0e: %d bits differ, %d reported, %.0f expected; non-finite %d'
                  % (p, diff, rep, exp, sum(st[c]['nonfinite'] for c in kf.CLASSES)))
            ok &= diff == rep and abs(rep - exp) < 6 * exp ** 0.5 + 1
            sets[p] = [(a.view(torch.int16) ^ b.view(torch.int16)) for a, b in zip(before, after)]
        sup = all(bool(((s & ~b) == 0).all()) for s, b in zip(sets[1e-3], sets[3e-3]))
        print('4. flips at 1e-3 are a subset of flips at 3e-3 (dense path): %s' % sup)
        ok &= sup
        for c in kf.CLASSES:          # flips in only one class must reach the next forward pass (sliding layers hold views)
            x, st = self._nll_item(0, {c: 1e-3}, 0)
            print('4b. flips in %s only (%d bits): NLL %.6f vs %.6f without' % (c, st[c]['flipped'], x, nll_c))
            ok &= x != nll_c
        lg = self._mmlu_item(0, zero, 0)
        print('5. MMLU item 0 without flips: correct=%s, -log p(answer)=%.3f; prompt %d tokens'
              % (lg[0], lg[1], len(self.mmlu[0][0])))
        print('CHECK', 'PASSED' if ok else 'FAILED')
        if not ok:
            raise SystemExit(1)

    def meta(self):
        import transformers
        src = os.path.join(self.data, 'sources.json')
        return {'model': self.model_name, 'model_revision': getattr(self.model.config, '_commit_hash', None),
                'transformers': transformers.__version__, 'torch': torch.__version__,
                'gpu': torch.cuda.get_device_name(0), 'attn': self.attn, 'context': self.context, 'cont': self.cont,
                'n_windows': len(self.windows), 'n_mmlu': len(self.mmlu), 'layer_classes': self.classes,
                'dense_p': kf.DENSE_P, 'data': json.load(open(src)) if os.path.exists(src) else None}
