import argparse

import torch
from torch.utils.data import DataLoader

from src.dataset import (
    DDishDataset,
    collate_ddish,
    load_records,
    split_by_source,
)
from src.model_variants import MODEL_NAMES, MODEL_SIZES, ModelConfig, build_model
from src.losses import DDishLoss


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_NAMES, default="baseline")
    parser.add_argument("--size", choices=MODEL_SIZES, default="n")
    parser.add_argument("--p2-detection", action="store_true")
    args: argparse.Namespace = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    records = load_records("data/raw")
    train, _, _ = split_by_source(records, seed=42)

    loader = DataLoader(
        DDishDataset(train),
        batch_size=2,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_ddish,
    )

    batch = next(iter(loader))

    images = batch["images"].to(device)
    targets = batch["targets"]

    config: ModelConfig = ModelConfig(name=args.model, size=args.size, p2_detection=args.p2_detection)
    model = build_model(config).to(device)
    model.train()

    criterion = DDishLoss(model)

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=1e-4,
        weight_decay=1e-4,
    )

    print("\nInput:", tuple(images.shape))

    optimizer.zero_grad(set_to_none=True)

    predictions = model(images)

    loss, details = criterion(predictions, targets)

    print("\nSegmentation loss:", details["segmentation"].item())
    print("Detection loss:", details["detection"].item())
    print("Total loss:", loss.item())

    print("\nSegmentation components:")
    for name, value in details["seg_components"].items():
        print(f"  {name}: {value.item():.6f}")

    print("\nDetection components:")
    for name, value in details["det_components"].items():
        print(f"  {name}: {value.item():.6f}")

    assert loss.ndim == 0
    assert torch.isfinite(loss), "Loss is NaN or Inf"

    loss.backward()

    for level, branch in enumerate(model.signal_head.cv3):
        for name, parameter in branch.named_parameters():
            assert parameter.requires_grad, f"Frozen classifier parameter: {level}.{name}"
            assert parameter.grad is not None, f"Missing classifier gradient: {level}.{name}"
            assert torch.isfinite(parameter.grad).all().item(), f"Invalid classifier gradient: {level}.{name}"

    for name, module in [
        ("Shared", model.shared),
        ("Nucleus", model.nucleus_head),
        ("Signals", model.signal_head),
    ]:
        gradients = [
            p.grad for p in module.parameters()
            if p.grad is not None
        ]

        assert gradients, f"No gradients for {name}"
        assert all(
            torch.isfinite(g).all().item()
            for g in gradients
        ), f"Non-finite gradients for {name}"

        nonzero = any(
            torch.count_nonzero(g).item() > 0
            for g in gradients
        )

        assert nonzero, f"All gradients are zero for {name}"

        print(f"{name}: gradients OK")

    if config.name in ("p3_relocated", "p3_attention"):
        # New high-resolution modules must receive trainable gradients.
        new_modules = (
            ("p3_sppf", "p3_attention")
            if config.name == "p3_relocated"
            else ("p3_attention",)
        )
        for name in new_modules:
            module = getattr(model, name)
            grads = [p.grad for p in module.parameters()]
            assert grads and all(g is not None and torch.isfinite(g).all() for g in grads), (
                f"Missing or invalid gradients for {name}"
            )
            print(f"{name}: gradients OK")

    torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_norm=10.0
    )

    optimizer.step()

    print("\nOPTIMIZER STEP PASSED")


if __name__ == "__main__":
    main()
