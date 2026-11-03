import logging

from torch.nn import Module

from .normuon import NorMuon

logger = logging.getLogger(__name__)


def setup_optimizer_param_groups(
    model: Module,
    algorithm: str,
    muon_lr: float,
    embed_lr: float,
    scalar_lr: float,
    low_rank_lr: float,
    decoupled_wd: float,
    betas: tuple[float, float],
):
    if algorithm == "muon":
        raise NotImplementedError(
            "An efficient muon implementation is currently unavailable."
        )
    elif algorithm != "normuon":
        raise ValueError("algorithm must be 'muon' or 'normuon'.")

    param_groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        name_shape = f"{name!r} {tuple(param.shape)}"

        old_attrs = ("_is_scalar", "_is_embed", "_is_output")
        if any(hasattr(param, attr) for attr in old_attrs):
            logger.warning(
                f"Parameter {name_shape} has deprecated optimizer attributes: "
                + f"{[attr for attr in old_attrs if hasattr(param, attr)]}. "
                + "Use _group instead."
            )

        if not hasattr(param, "_group") or param._group == "muon":  # pyright: ignore
            if param.ndim >= 2:
                group = "muon"
            elif not hasattr(param, "_group"):
                raise ValueError(
                    f"Parameter {name_shape} with <2 dims must be assigned a _group."
                )
            else:
                raise ValueError(
                    f"Parameter {name_shape} with <2 dims cannot be assigned group 'muon'."
                )
        elif param._group not in ("embed", "scalar", "low_rank"):  # pyright: ignore
            raise ValueError(
                f"Parameter {name_shape} has invalid _group attribute: {param._group}. "
                f"Expected 'muon', 'embed', 'scalar', or 'low_rank'."
            )
        else:
            group = str(param._group)

        if hasattr(param, "_no_wd"):
            logger.warning("_no_wd is deprecated, use _no_weight_decay instead")
            if not hasattr(param, "_no_weight_decay"):
                param._no_weight_decay = param._no_wd  # type: ignore
        if hasattr(param, "_no_weight_decay") and param._no_weight_decay:
            group = group + "_no_weight_decay"

        logger.info(f"Parameter {name_shape} assigned to group {group!r}.")
        param_groups.setdefault(group, []).append(param)

    total_params, total_tensors = 0, 0
    for group, params in param_groups.items():
        n_params = sum(p.numel() for p in params)
        total_params += n_params
        total_tensors += len(params)
        logger.info(
            f"> Group {group}: {n_params:,} parameters over {len(params):,} tensors"
        )
    logger.info(f"Total: {total_params:,} parameters over {total_tensors:,} tensors")

    parameters = []
    for group, params in param_groups.items():
        lr = dict(
            muon=muon_lr,
            embed=embed_lr,
            scalar=scalar_lr,
            low_rank=low_rank_lr,
        )[group.removesuffix("_no_weight_decay")]
        weight_decay = (
            decoupled_wd / lr if not group.endswith("_no_weight_decay") else 0.0
        )
        parameters.append(
            dict(
                algorithm=algorithm if group.startswith("muon") else "adamw",
                params=params,
                lr=lr,
                weight_decay=weight_decay,
            )
        )

    optimizer = NorMuon(parameters, betas=betas, nesterov=True)

    for group in optimizer.param_groups:
        assert "initial_lr" not in group
        group["initial_lr"] = group["lr"]
        group["initial_wd"] = group["weight_decay"]
    return optimizer
