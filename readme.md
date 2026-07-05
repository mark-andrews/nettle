# nettle

A small, high-level interface to PyTorch for building, training, and evaluating standard neural network architectures, multilayer perceptrons, convolutional networks, and more, in a handful of lines.

## Install

    pip install git+https://github.com/mark-andrews/nettle.git

To pick up later updates, re-run the same command with `--force-reinstall --no-deps`:

    pip install --force-reinstall --no-deps git+https://github.com/mark-andrews/nettle.git

## Example

    import nettle

    data = nettle.load_data("fashion")
    model = nettle.build_mlp(hidden=64)
    trainer = nettle.Trainer(model)
    trainer.fit(data, epochs=10)
    trainer.plot_loss()
