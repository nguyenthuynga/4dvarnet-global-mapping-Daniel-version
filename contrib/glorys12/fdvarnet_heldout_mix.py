"""
4DVarNet (GradSolver) trained like the UNet held-out / mixed OSSE+OSE runs.

LitUnetReal (real_random_heldoutloss.py) already runs a 4DVarNet solver (same forward and base_step
as Lit4dVarNetRealSparse), and it has the two-source step (OSE + OSSE batches) and the held-out
safeguards. But its loss has no prior-cost term, which every 4DVarNet run had through
Lit4dVarNetRealSparse. This class adds it back, exactly as Lit4dVarNetRealSparse computes it:
    loss = w_mse * mse + w_grad_mse * grad + w_prior * (prior_cost(out) + prior_cost(tgt))
Logged as {phase}_ploss_out / {phase}_ploss_gt, as in Lit4dVarNetRealSparse
(in a mixed step: train_ose_ploss_out, train_osse_ploss_out, ...).

Put this file in contrib/glorys12/, next to real_random_heldoutloss.py (which stays unchanged).
"""
import torch

from .real_random_heldoutloss import LitUnetReal


class Lit4dVarNetHeldoutMix(LitUnetReal):
    def step(self, batch, phase):
        training_loss, out = super().step(batch, phase)
        if training_loss is None:                      # batch skipped (too few target pixels)
            return training_loss, out
        # same prior term as Lit4dVarNetRealSparse.step (out is detached there too)
        ploss_out, ploss_gt = self.loss_prior(batch, out.detach(), phase)
        with torch.no_grad():
            self.log(f"{phase}_ploss_out", ploss_out, prog_bar=False, on_step=False, on_epoch=True)
            self.log(f"{phase}_ploss_gt", ploss_gt, prog_bar=False, on_step=False, on_epoch=True)
        return training_loss + self.w_prior * ploss_out + self.w_prior * ploss_gt, out