"""Mandatory target-GPU preflight; saves failures as well as successes."""
from pathlib import Path
from contextlib import contextmanager
import platform
import torch
import transformers
from huggingface_hub import HfApi
from .runtime import Runtime, MODEL
from .core import write_json, VARIANTS, sha, code_fingerprint
from .data import load_study
from .masking import spans_from_text_tokens


def logit_diagnostics(full, cached):
    if full.shape != cached.shape:
        raise RuntimeError(f'Logit shape mismatch: {full.shape} versus {cached.shape}')
    a, b = full.float(), cached.float()
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    if not finite:
        return {'finite': False, 'top1_agreement': False, 'fp32_allclose': False}
    delta = (a - b).abs()
    top = a.topk(2, dim=-1).values
    lp, lq = a.log_softmax(-1), b.log_softmax(-1)
    return dict(finite=True, shape=list(a.shape), max_abs=float(delta.max()),
        mean_abs=float(delta.mean()), p99_abs=float(torch.quantile(delta.flatten(), .99)),
        per_position_max_abs=delta.amax(-1).flatten().tolist(),
        full_top1=a.argmax(-1).flatten().tolist(), cached_top1=b.argmax(-1).flatten().tolist(),
        top1_agreement=bool((a.argmax(-1) == b.argmax(-1)).all()),
        full_top1_margin=(top[..., 0] - top[..., 1]).flatten().tolist(),
        mean_kl_full_to_cached=float((lp.exp() * (lp-lq)).sum(-1).mean()),
        max_probability_difference=float((lp.exp()-lq.exp()).abs().max()),
        fp32_allclose=bool(torch.allclose(a, b, atol=1e-3, rtol=1e-4)))


@torch.no_grad()
def compare_cache(rt, audio, fp32=False):
    """Teacher-force identical tokens; compare logits predicting identical positions."""
    x = rt.encode(audio)
    if fp32:
        x = {k: v.float() if v.is_floating_point() else v for k, v in x.items()}
    plen = x['input_ids'].shape[1]
    suffix = rt.target_ids('Hello. [CC] A different speaker.')
    ids = torch.cat([x['input_ids'], torch.tensor([suffix], device=rt.device)], dim=1)
    if ids.shape[1] > rt.context_limit:
        raise ValueError('Smoke sequence exceeds context limit')
    mask = x.get('attention_mask', torch.ones_like(x['input_ids']))
    if mask.shape != x['input_ids'].shape or not bool(mask.all()):
        raise ValueError('Smoke currently requires a single unpadded prompt')
    if rt.hook:
        rt.hook.set_spans(spans_from_text_tokens(rt.processor.tokenizer, suffix, plen))
    # Do not allocate vocabulary logits for every audio-prefix position.
    full = rt.model(input_ids=ids, input_features=x['input_features'],
        attention_mask=torch.ones_like(ids), cache_position=torch.arange(ids.shape[1], device=rt.device),
        use_cache=False, logits_to_keep=len(suffix)+1).logits.detach().float().cpu()
    parts, past = [], None
    for j in range(len(suffix)+1):
        cur = x['input_ids'] if j == 0 else ids[:, plen+j-1:plen+j]
        if rt.hook:
            rt.hook.set_spans(spans_from_text_tokens(rt.processor.tokenizer, suffix[:j], plen))
        kw = {'input_features': x['input_features']} if j == 0 else {}
        out = rt.model(input_ids=cur, past_key_values=past, use_cache=True, logits_to_keep=1,
            cache_position=torch.arange(plen, device=rt.device) if j == 0 else torch.tensor([plen+j-1], device=rt.device),
            attention_mask=torch.ones((1, plen+j), device=rt.device, dtype=torch.long), **kw)
        parts.append(out.logits.detach().float().cpu())
        past = out.past_key_values
    return logit_diagnostics(full, torch.cat(parts, dim=1))


@contextmanager
def fp32_diagnostic(model):
    """Temporary FP32 reference, restoring mixed parameter/buffer dtypes on exit."""
    parameters = [(p, p.dtype) for p in model.parameters() if p.is_floating_point()]
    buffers = [(m, name, b.dtype) for m in model.modules()
               for name, b in m.named_buffers(recurse=False) if b.is_floating_point()]
    matmul, cudnn = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model.float()
        yield
    finally:
        for p, dtype in parameters:
            p.data = p.data.to(dtype=dtype)
        for module, name, dtype in buffers:
            module._buffers[name] = module._buffers[name].to(dtype=dtype)
        torch.backends.cuda.matmul.allow_tf32 = matmul
        torch.backends.cudnn.allow_tf32 = cudnn
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def cache_gate(bf16, fp32=None):
    """Conservative smoke criterion, not a universal numerical tolerance claim."""
    if not bf16.get('finite'):
        return False
    if fp32 is None and bf16.get('top1_agreement') and bf16['max_abs'] <= .3:
        return True
    return bool(fp32 and fp32.get('finite') and fp32.get('fp32_allclose')
                and fp32.get('top1_agreement'))


def smoke_full(a):
    report = dict(preflight_status='failed', gradient_check=False, cache_check=False,
                  code_fingerprint=code_fingerprint(), variant=a.variant,
                  python=platform.python_version(), torch=torch.__version__,
                  transformers=transformers.__version__, cuda_build=torch.version.cuda,
                  criteria={'bf16_max_abs': .3, 'require_top1_agreement': 'BF16 fast path or FP32 reference',
                            'cache_gate_version': 2,
                            'fp32_atol': 1e-3, 'fp32_rtol': 1e-4})
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    # Invalidate an older success even if this attempt fails during initialization.
    write_json(a.output, report)
    try:
        report['revision'] = HfApi().model_info(MODEL, revision=a.revision).sha
        report['data_lock_sha256'] = sha(Path(a.study)/'data_lock.json')
        row = load_study(a.study, 'train')[0]
        audio = Path(a.study)/row['audio']
        rt = Runtime(a.variant, report['revision'], a.cache, train=True)
        report['gpu'] = torch.cuda.get_device_name()
        report.update(rt.validate_template(audio, row))
        loss = rt.loss(audio, row)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError('Nonfinite training loss')
        loss.backward()
        gradients = [p.grad for p in rt.model.parameters() if p.requires_grad and p.grad is not None]
        report['loss'] = float(loss.detach())
        report['gradient_check'] = bool(gradients and all(bool(torch.isfinite(g).all()) for g in gradients)
                                        and any(bool((g != 0).any()) for g in gradients))
        if not report['gradient_check']:
            raise RuntimeError('No finite nonzero LoRA gradients, or a nonfinite gradient was found')
        rt.model.zero_grad(set_to_none=True)
        del loss, gradients
        rt.model.eval()
        report['bf16_cache'] = compare_cache(rt, audio)
        write_json(a.output, report)
        bf16 = report['bf16_cache']
        if bf16.get('finite') and (bf16['max_abs'] > .3 or not bf16['top1_agreement']):
            print('Running FP32 cache diagnostic; this temporarily needs more GPU memory.', flush=True)
            torch.cuda.empty_cache()
            with fp32_diagnostic(rt.model):
                report['fp32_cache'] = compare_cache(rt, audio, fp32=True)
        report['cache_check'] = cache_gate(bf16, report.get('fp32_cache'))
        if not report['cache_check']:
            raise RuntimeError('Cache consistency check failed. See BF16/FP32 diagnostics in '+str(a.output))
        report['cache_check_basis'] = 'fp32_reference' if 'fp32_cache' in report else 'bf16_fast_path'
        report['numerical_warnings'] = []
        if 'fp32_cache' in report:
            warning = ('FP32 cache comparison passed; BF16 paths differ numerically. '
                       'BF16 greedy outputs may differ, especially near tied scores. '
                       'This probe does not guarantee equivalence on all recordings.')
            report['numerical_warnings'].append(warning)
            print('WARNING: '+warning, flush=True)
        report['generation'] = rt.infer(audio, min(a.max_new_tokens, 32))
        report['mask_hook_calls'] = rt.hook.calls if rt.hook else 0
        if VARIANTS[a.variant]['mask'] and not report['mask_hook_calls']:
            raise RuntimeError('Mask hook never ran')
        report['peak_memory_gb'] = torch.cuda.max_memory_allocated()/1e9
        report['preflight_status'] = 'passed'
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        write_json(a.output, report)
    print('GPU preflight passed:', a.output, flush=True)
