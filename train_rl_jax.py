"""Entry point for the JAX port of train_rl.py. Kept import-free at module level so that
`spawn`-ed eval workers (which re-import __main__) never import jax."""
if __name__ == "__main__":
    from jax_ibrl.train_rl import main

    main()
