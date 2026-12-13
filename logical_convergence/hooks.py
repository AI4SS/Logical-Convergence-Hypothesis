"""Last-prompt-token attention interventions for Hugging Face Llama and Qwen2.

Each context wraps one call to a model in eval mode. Pass the full prompt
without past_key_values, with a binary left-padding mask for padded inputs.
"""

from contextlib import ExitStack, contextmanager
from inspect import signature
from numbers import Integral

import torch

__all__ = [
    "capture_heads", "patch_heads", "transplant_weights", "paired_margins",
    "mlp_path", "steer_residual",
]


def _eval_model(model):
    if getattr(getattr(model, "config", None), "model_type", None) not in {"llama", "qwen2"}:
        raise ValueError("expected a Hugging Face Llama or Qwen2 model")
    if model.training:
        raise ValueError("put the model in eval mode before intervening")


def _index(value, size, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value < size:
        raise ValueError(f"{name} must be an integer in [0, {size})")
    return int(value)


def _projections(model, heads):
    _eval_model(model)
    layers = getattr(model, "model", model).layers
    if not heads:
        raise ValueError("select at least one layer and query head")
    num_heads = model.config.num_attention_heads
    for layer, selected in heads.items():
        layer = _index(layer, len(layers), "layer index")
        selected = tuple(_index(head, num_heads, "query head index") for head in selected)
        if len(set(selected)) != len(selected):
            raise ValueError(f"duplicate query head in layer {layer}")
        attn = layers[layer].self_attn
        head_dim = attn.head_dim
        width = num_heads * head_dim
        hidden_size = model.config.hidden_size
        _check_linear(attn.o_proj, (hidden_size, width), "o_proj")
        columns = [
            offset
            for head in selected
            for offset in range(head * head_dim, (head + 1) * head_dim)
        ]
        yield layer, attn, width, columns


def _check_linear(projection, shape, name):
    if (
        not isinstance(projection, torch.nn.Linear)
        or projection.weight.shape != shape
        or not projection.weight.is_floating_point()
        or projection.weight.is_meta
    ):
        raise ValueError(f"expected a dense {name} with weight shape {shape}")


@contextmanager
def _prompt_forward(model):
    """Manage temporary hooks and validate one ordinary prompt forward."""
    _eval_model(model)
    bind = signature(model.forward).bind
    called = False

    def check_prompt(module, args, kwargs):
        nonlocal called
        if called:
            raise RuntimeError("run exactly one prompt forward per intervention context")
        called = True
        _eval_model(module)
        arguments = bind(*args, **kwargs).arguments
        if arguments.get("past_key_values") is not None:
            raise ValueError("pass the full prompt without past_key_values")
        mask = arguments.get("attention_mask")
        if mask is not None:
            tokens = arguments.get("input_ids")
            if tokens is None:
                tokens = arguments.get("inputs_embeds")
            if (
                not isinstance(mask, torch.Tensor)
                or mask.ndim != 2
                or mask.is_complex()
                or tokens is None
                or mask.shape != tokens.shape[:2]
                or mask.numel() == 0
                or not torch.all((mask == 0) | (mask == 1))
                or not torch.all(mask[:, -1] == 1)
                or not torch.all(mask[:, 1:] >= mask[:, :-1])
            ):
                raise ValueError("attention_mask must be a binary left-padded prompt mask")

    with ExitStack() as stack:
        stack.callback(model.register_forward_pre_hook(check_prompt, with_kwargs=True).remove)
        yield stack
        if not called:
            raise RuntimeError("run exactly one prompt forward per intervention context")


def _last_token(inputs, width):
    (values,) = inputs
    if values.ndim != 3 or not all(values.shape[:2]) or values.shape[2] != width:
        raise ValueError(f"expected o_proj inputs of shape (batch, tokens, {width})")
    return values[:, -1, :]


def _check_applied(seen, layers):
    missing = set(layers) - seen
    if missing:
        raise RuntimeError(f"o_proj hook did not run in layers {sorted(missing)}")


@contextmanager
def capture_heads(model, heads):
    """Yield a cache filled by one unpadded or left-padded eval prompt forward.

    Map zero-based layer indices to ordered sequences of distinct query-head
    indices. Each cache entry is a detached tensor of shape
    ``(batch, len(heads[layer]), head_dim)`` before the layer's output
    projection at the last prompt token. Entries stay on their original devices.
    """
    selected = list(_projections(model, heads))
    cache = {}

    def capture(layer, head_dim, width, columns):
        def hook(_projection, inputs):
            last = _last_token(inputs, width)
            cache[layer] = last[:, columns].detach().reshape(last.shape[0], -1, head_dim)

        return hook

    with _prompt_forward(model) as stack:
        for layer, attn, width, columns in selected:
            hook = capture(layer, attn.head_dim, width, columns)
            stack.callback(attn.o_proj.register_forward_pre_hook(hook).remove)
        yield cache
    _check_applied(cache.keys(), heads)


def _cache_entry(cache, layer, shape):
    values = cache.get(layer)
    if (
        not isinstance(values, torch.Tensor)
        or not values.is_floating_point()
        or values.is_meta
        or values.ndim != 3
        or values.shape[1:] != shape
    ):
        raise ValueError(f"expected a layer {layer} cache of shape (batch, {shape[0]}, {shape[1]})")
    return values.detach()


def _basis(bases, layer, hidden_size):
    basis = bases.get(layer) if bases is not None else None
    if (
        not isinstance(basis, torch.Tensor)
        or not basis.is_floating_point()
        or basis.is_meta
        or basis.shape != (hidden_size, 2)
    ):
        raise ValueError(f"expected a layer {layer} basis of shape ({hidden_size}, 2)")
    columns = basis.detach().to(torch.promote_types(basis.dtype, torch.float32))
    eye = torch.eye(2, device=columns.device, dtype=columns.dtype)
    tolerance = max(1e-5, 2 * torch.finfo(basis.dtype).eps)
    with torch.autocast(device_type=columns.device.type, enabled=False):
        gram = columns.T @ columns
    if not torch.allclose(gram, eye, atol=tolerance, rtol=0):
        raise ValueError(f"layer {layer} basis columns must be orthonormal")
    return columns


@contextmanager
def patch_heads(model, heads, cache, *, bases=None, component="full", recipient_cache=None):
    """Patch one eval prompt forward at the last token of each selected layer.

    Pass a donor cache captured with the same head order, batch size and batch
    order as the recipient. With ``component="full"``, replace the selected
    heads before the recipient's output projection by default. For ``"parallel"`` or
    ``"orthogonal"``, add the corresponding part of the projected
    donor-minus-live-recipient difference. Supply ``bases[layer]`` as a tensor
    with two orthonormal columns in residual space for these components.

    With ``recipient_cache``, compute donor-minus-recipient differences from
    the two supplied caches for every component, and add the resulting updates
    to the live projection outputs. This keeps each layer's update fixed when
    earlier layers are also patched. Capture the recipient cache before patching.
    """
    if component not in {"full", "parallel", "orthogonal"}:
        raise ValueError("component must be 'full', 'parallel' or 'orthogonal'")
    replace = component == "full" and recipient_cache is None
    seen = set()

    def patch(layer, width, columns, donor, reference, basis):
        def replacement(_projection, inputs):
            last = _last_token(inputs, width)
            check_batch(last)
            values = inputs[0].clone()
            values[:, -1, columns] = donor.flatten(1).to(last)
            seen.add(layer)
            return (values,)

        def update(projection, inputs, output):
            last = _last_token(inputs, width)
            check_batch(last)
            dtype = torch.promote_types(projection.weight.dtype, torch.float32)
            with torch.autocast(device_type=last.device.type, enabled=False):
                source = donor.flatten(1).to(device=last.device, dtype=dtype)
                target = last[:, columns] if reference is None else reference.flatten(1)
                change = source - target.to(source)
                delta = change @ projection.weight[:, columns].to(source).T
                if basis is not None:
                    q = basis.to(delta)
                    parallel = (delta @ q) @ q.T
                    delta = parallel if component == "parallel" else delta - parallel
            patched = output.clone()
            patched[:, -1, :] += delta.to(output)
            seen.add(layer)
            return patched

        def check_batch(last):
            if last.shape[0] != donor.shape[0]:
                raise ValueError(f"layer {layer} cache batch size must match the prompt batch")

        return replacement if replace else update

    with _prompt_forward(model) as stack:
        for layer, attn, width, columns in _projections(model, heads):
            shape = (len(columns) // attn.head_dim, attn.head_dim)
            donor = _cache_entry(cache, layer, shape)
            reference = None
            if recipient_cache is not None:
                reference = _cache_entry(recipient_cache, layer, shape)
                if reference.shape != donor.shape:
                    raise ValueError(f"layer {layer} donor and recipient cache shapes must match")
            basis = None if component == "full" else _basis(bases, layer, attn.o_proj.out_features)
            hook = patch(layer, width, columns, donor, reference, basis)
            projection = attn.o_proj
            handle = (
                projection.register_forward_pre_hook(hook)
                if replace
                else projection.register_forward_hook(hook)
            )
            stack.callback(handle.remove)
        yield
    _check_applied(seen, heads)


@contextmanager
def transplant_weights(recipient, donor, heads):
    """Copy selected Q rows, optional Q-bias entries and O columns for one forward.

    Use matching dense Llama or Qwen2 checkpoints in eval mode. The context
    disables gradient recording and restores the recipient in place on exit.
    """
    selected = list(_projections(recipient, heads))
    sources = list(_projections(donor, heads))
    if recipient.config.model_type != donor.config.model_type:
        raise ValueError("recipient and donor must have the same model type")
    transfers = []
    for (layer, target, width, index), (_, source, src_width, src_index) in zip(selected, sources):
        if (
            width != src_width
            or target.head_dim != source.head_dim
            or target.o_proj.weight.shape != source.o_proj.weight.shape
        ):
            raise ValueError(f"layer {layer} donor and recipient attention dimensions must match")
        q_shape = (width, target.o_proj.out_features)
        _check_linear(target.q_proj, q_shape, "q_proj")
        _check_linear(source.q_proj, q_shape, "q_proj")
        transfers.extend([
            (target.q_proj.weight, index, source.q_proj.weight, src_index),
            (target.o_proj.weight, (slice(None), index), source.o_proj.weight, (slice(None), src_index)),
        ])
        if (target.q_proj.bias is None) != (source.q_proj.bias is None):
            raise ValueError(f"layer {layer} donor and recipient must agree on query bias")
        if target.q_proj.bias is not None:
            transfers.append((target.q_proj.bias, index, source.q_proj.bias, src_index))

    with torch.no_grad(), _prompt_forward(recipient) as stack:
        for parameter, index, source, src_index in transfers:
            stack.callback(parameter.__setitem__, index, parameter[index].clone())
            parameter[index] = source[src_index].to(parameter)
        yield


@torch.inference_mode()
def paired_margins(model, heads, true_batch, other_batch, token_ids, *,
                   bases=None, component="full"):
    """Return the four margin arrays for patch_effects on one matched batch.

    token_ids is (True, alternative). Both patch directions use the fixed
    clean difference at each layer. Pass tokenized batches without generation
    arguments. Concatenate batches before filtering and computing ratios.
    """
    true_id, other_id = token_ids
    if true_id == other_id:
        raise ValueError("the two answers must use distinct tokens")

    def margin(batch):
        logits = model(**batch, use_cache=False, return_dict=True).logits[:, -1]
        return (logits[:, true_id].float() - logits[:, other_id].float()).cpu().numpy()

    with capture_heads(model, heads) as donor:
        clean_true = margin(true_batch)
    with capture_heads(model, heads) as recipient:
        clean_other = margin(other_batch)
    with patch_heads(model, heads, donor, recipient_cache=recipient,
                     bases=bases, component=component):
        forward = margin(other_batch)
    with patch_heads(model, heads, recipient, recipient_cache=donor,
                     bases=bases, component=component):
        reverse = margin(true_batch)
    return clean_true, clean_other, forward, reverse


@contextmanager
def mlp_path(model, layer, *, frozen=None):
    """Capture pre-MLP residual and MLP update, optionally freezing that update.

    The post-attention norm input is the residual before the MLP. Passing a
    previously captured update holds the last-token MLP path at its clean value.
    """
    _eval_model(model)
    blocks = getattr(model, "model", model).layers
    block = blocks[_index(layer, len(blocks), "layer index")]
    cache = {}

    def before(_module, inputs):
        cache["pre"] = inputs[0][:, -1].detach().clone()

    def after(_module, inputs, output):
        if frozen is not None:
            if frozen.shape != output[:, -1].shape:
                raise ValueError("the frozen update must match batch and hidden dimensions")
            output = output.clone()
            output[:, -1] = frozen.to(output)
        cache["update"] = output[:, -1].detach().clone()
        return output

    with _prompt_forward(model) as stack:
        stack.callback(block.post_attention_layernorm.register_forward_pre_hook(before).remove)
        stack.callback(block.mlp.register_forward_hook(after).remove)
        yield cache


@contextmanager
def steer_residual(model, layer, delta):
    """Add a supplied (D,) or (batch, D) tensor at the block's last output token."""
    _eval_model(model)
    blocks = getattr(model, "model", model).layers
    block = blocks[_index(layer, len(blocks), "layer index")]

    def steer(_module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if delta.shape not in (hidden.shape[-1:], hidden[:, -1].shape):
            raise ValueError("expected one direction or one update per batch row")
        changed = hidden.clone()
        changed[:, -1] += delta.to(hidden)
        return (changed, *output[1:]) if isinstance(output, tuple) else changed

    with _prompt_forward(model) as stack:
        stack.callback(block.register_forward_hook(steer).remove)
        yield
