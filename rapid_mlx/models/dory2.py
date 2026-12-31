"""Compatibility for the Dory2.0 LayerFit TCQ checkpoint's Metal kernels."""


def configure_trellis_decode(model, config: dict) -> None:
    if (
        config.get("model_type") != "dory2"
        or config.get("model_file") != "dory2_tcq.py"
        or not config.get("trellis")
    ):
        return

    # mlx-lm imports the checkpoint model into fresh module globals for each
    # load. Keep the adjustment there, so other checkpoints retain their own
    # kernel factory and the repository-code consent stays in the loader.
    model_globals = getattr(model.__init__, "__globals__", {})
    kernel_factory = model_globals.get("_kernel")
    if not callable(kernel_factory):
        return

    def kernel(name, *args, **kwargs):
        launch = kernel_factory(name, *args, **kwargs)
        if name != "few":
            return launch

        def launch_few(**dispatch):
            if dispatch["threadgroup"] == (1024, 1, 1):
                # The shader partitions its input tiles across S slices with
                # four SIMD groups each. Four slices cover the same tiles
                # with 512 threads, within the limit on older Apple GPUs.
                width, height, depth = dispatch["grid"]
                dispatch["grid"] = (width // 2, height, depth)
                dispatch["threadgroup"] = (512, 1, 1)
                dispatch["template"] = [
                    (key, 4 if key == "S" else value)
                    for key, value in dispatch["template"]
                ]
            return launch(**dispatch)

        return launch_few

    model_globals["_kernel"] = kernel
