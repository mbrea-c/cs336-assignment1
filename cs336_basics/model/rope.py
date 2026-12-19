import torch


class Rope(torch.nn.Module):
    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device: torch.device | None = None,
    ):
        super().__init__()
        raise NotImplementedError()

    def forward(  # ty: ignore[invalid-mutable-override]
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError()
