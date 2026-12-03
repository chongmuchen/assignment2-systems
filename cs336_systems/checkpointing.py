"""Layer-group and recursive activation checkpointing."""

from torch.utils.checkpoint import checkpoint


def checkpoint_layers(layers, hidden, *, chunk=0, recursive=False):
    if chunk < 0 or (chunk and recursive):
        raise ValueError("choose either a positive chunk size or recursive checkpointing")

    def apply_range(x, start, end):
        for index in range(start, end):
            x = layers[index](x)
        return x

    def apply_tree(x, start, end):
        if end - start <= 1:
            return apply_range(x, start, end)
        middle = (start + end) // 2
        x = checkpoint(lambda value: apply_tree(value, start, middle), x, use_reentrant=False)
        return apply_tree(x, middle, end)

    if recursive:
        return apply_tree(hidden, 0, len(layers))
    if not chunk:
        return apply_range(hidden, 0, len(layers))
    for start in range(0, len(layers), chunk):
        end = min(start + chunk, len(layers))
        hidden = checkpoint(lambda x, start=start, end=end: apply_range(x, start, end), hidden, use_reentrant=False)
    return hidden


def checkpoint_sublayers(layers, hidden):
    """Checkpoint each attention and feed-forward residual sublayer independently."""
    for layer in layers:
        def attention(x, layer=layer):
            return x + layer.attn(layer.ln1(x))

        def feed_forward(x, layer=layer):
            return x + layer.ffn(layer.ln2(x))

        hidden = checkpoint(attention, hidden, use_reentrant=False)
        hidden = checkpoint(feed_forward, hidden, use_reentrant=False)
    return hidden
