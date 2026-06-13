"""Hydra entry point: resolves the composed config and dispatches to the experiment."""
import hydra
from omegaconf import DictConfig, OmegaConf


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg, resolve=True))
    name = cfg.experiment.name
    if name == "smoke":
        from src.experiments.runner import run_one_seed

        metrics = run_one_seed(cfg, cfg.experiment.datasets[0], cfg.run.seeds[0], cfg.encoder.type)
        print({k: v for k, v in metrics.items() if not isinstance(v, dict)})
    elif name == "spec_h0":
        from src.experiments.spec_h0 import run

        run(cfg)
    elif name == "spec_h1":
        from src.experiments.spec_h1 import run

        run(cfg)
    elif name == "spec_h2":
        from src.experiments.spec_h2 import run

        run(cfg)
    elif name == "sweep_h2":
        from src.experiments.sweep_h2 import run

        run(cfg)
    elif name == "sweep_h3":
        from src.experiments.sweep_h3 import run

        run(cfg)
    elif name == "spec_h4":
        from src.experiments.spec_h4 import run

        run(cfg)
    elif name == "sweep_h4":
        from src.experiments.sweep_h4 import run

        run(cfg)
    elif name == "sweep_h5":
        from src.experiments.sweep_h5 import run

        run(cfg)
    else:
        raise ValueError(f"Experiment '{name}' has no runner yet — later stage (R9)")


if __name__ == "__main__":
    main()
