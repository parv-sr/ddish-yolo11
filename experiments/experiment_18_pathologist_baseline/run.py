"""Train a fresh pathologist-only baseline, HBCH to SNG."""
from experiments.experiment_14_full_patches.run import main as train


def main(argv=None):
    train(argv, fresh_baseline=True, pathologist_only=True)


if __name__ == "__main__":
    main()
