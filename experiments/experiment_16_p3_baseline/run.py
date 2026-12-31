"""Fresh P3-attention baseline; original SNG-to-HBCH split."""
from experiments.experiment_14_full_patches.run import main as train

def main(argv=None):
    train(argv, fresh_baseline=True)

if __name__ == "__main__":
    main()
