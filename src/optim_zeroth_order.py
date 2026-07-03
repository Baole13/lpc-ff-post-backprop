import torch


class ZerothOrderLocalOptimizer:
    """
    SPSA-style zeroth-order optimizer used by the strict LPC-FF-ZO demo.
    """

    def __init__(self, params, lr=1e-4, eps=1e-3, weight_decay=0.0, directions_per_step=1):
        self.params = [p for p in params if p.requires_grad]
        self.lr = lr
        self.eps = eps
        self.weight_decay = weight_decay
        self.directions_per_step = directions_per_step

    @torch.no_grad()
    def _sample_rademacher(self, p):
        return torch.empty_like(p).bernoulli_(0.5).mul_(2.0).sub_(1.0)

    @torch.no_grad()
    def step(self, loss_fn):
        if len(self.params) == 0:
            return float(loss_fn().detach().cpu())

        total_loss_value = 0.0
        for _ in range(self.directions_per_step):
            directions = [self._sample_rademacher(p) for p in self.params]

            for p, u in zip(self.params, directions):
                p.add_(self.eps * u)
            loss_plus = float(loss_fn().detach().cpu())

            for p, u in zip(self.params, directions):
                p.add_(-2.0 * self.eps * u)
            loss_minus = float(loss_fn().detach().cpu())

            for p, u in zip(self.params, directions):
                p.add_(self.eps * u)

            coeff = (loss_plus - loss_minus) / (2.0 * self.eps)
            scale = self.lr / max(1, self.directions_per_step)

            for p, u in zip(self.params, directions):
                if self.weight_decay > 0:
                    p.mul_(1.0 - scale * self.weight_decay)
                p.add_(-scale * coeff * u)

            total_loss_value += 0.5 * (loss_plus + loss_minus)

        return total_loss_value / self.directions_per_step
