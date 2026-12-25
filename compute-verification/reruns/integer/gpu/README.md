# Replay and proof across chips

Runs `replay/` and `proof/` on a GPU, then checks everything on a different machine.

1. `make_inputs.py` writes the requests. They hold no secret key.
2. `operator.py` runs on the GPU. It rebuilds the integer model from the public checkpoint, serves 16 new replies,
   replays the fixed cases and writes proofs.
3. `compare.py` runs here on an AMD CPU. It holds the published weights and the secret key.

From `reruns/integer`, run the GPU part with `COLAB_SESSION=<name> ../../tools/runner.sh run <label> gpu/operator.py`. Results are in `results/`.
