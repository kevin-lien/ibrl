"""Entry point for the JAX port of train_bc.py (see train_rl_jax.py for why this is tiny)."""
if __name__ == "__main__":
    from jax_ibrl.train_bc import main

    main()
