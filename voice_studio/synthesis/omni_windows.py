"""Stream OmniVoice decoder layers from the pinned BF16 checkpoint after cloning."""


class LayerStream:
    """Yield the original layers in order, releasing cold weights after each forward."""

    def __init__(self, layers, checkpoint, keep):
        """Retain an affordable hot prefix and map the tail lazily on each visit."""
        self.layers = layers
        self.path = str(checkpoint)
        self.keep = keep

    def __iter__(self):
        """Each conditional and unconditional pass starts with the same independent weights."""
        import mlx.core as mx

        yield from self.layers[:self.keep]
        if self.keep == len(self.layers):
            return
        # MLX loads safetensors lazily. Replace each consumed block with its
        # unevaluated equivalent so later passes don't retain all materialized layers.
        fresh = mx.load(self.path)
        for index in range(self.keep, len(self.layers)):
            layer = self.layers[index]
            prefix = f"llm.layers.{index}."
            weights = [(key[len(prefix):], value) for key, value in fresh.items() if key.startswith(prefix)]
            yield _Block(layer, weights)


class _Block:
    """Make the hidden state independent of its inputs before dropping the block."""

    def __init__(self, layer, weights=None):
        """Keep the original layer implementation and its next lazy binding."""
        self.layer = layer
        self.weights = weights

    def __call__(self, hidden):
        """Finish exactly one layer on the original device and restore its lazy weights."""
        import mlx.core as mx

        result = self.layer(hidden)
        mx.eval(result)
        if self.weights is not None:
            self.layer.load_weights(self.weights)
        return result


def after_prompt(model, tokens, path, plan):
    """Finish the one-time audio encoder and preserve the decoder for every phrase."""
    import mlx.core as mx

    mx.eval(tokens)
    codec = model.audio_tokenizer
    for name in ("semantic_model", "encoder_semantic", "acoustic_encoder", "fc"):
        setattr(codec, name, None)
    # Complete each upsampling stage before building the next, larger waveform.
    decoder = codec.acoustic_decoder
    decoder.block = [_Block(block) for block in decoder.block]
    layers = model.backbone.layers
    if len(layers) != plan.layers:
        raise ValueError("OmniVoice checkpoint depth mismatch")
    model.backbone.layers = LayerStream(layers, path, plan.retained)
    mx.clear_cache()
