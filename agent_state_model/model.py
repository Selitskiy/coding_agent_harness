"""Boundary-conditioned agent-state estimation from precomputed message embeddings.
Adapted from the supplied agent_state_model_v2.py draft.
Run `python -m agent_state_model smoke-test` for synthetic checks (no downloads).
Inputs are standardized numerical features; text embeddings should be precomputed.
Each sequence contains m0 (prompt), followed by m1..mN. Right-pad with zeros.
Supports GRU and vanilla RNN cells, optional causal prediction/reconstruction feedback,
and optional initial and terminal boundary supervision.
"""
import torch
from torch import nn
import torch.nn.functional as F


def mlp(n_in, n_out, width):
    return nn.Sequential(nn.Linear(n_in, width), nn.GELU(), nn.Linear(width, n_out))


class AgentStateModel(nn.Module):
    def __init__(self, message_dim, code_dim, result_dim, hidden_dim=128,
                 init_mode='boundary', explicit_prior=False, *,
                 init_boundaries='both', cell_type='gru', rnn_nonlinearity='tanh',
                 feedback_mode='none', detach_feedback=False, boundary_masks=False):
        super().__init__()
        if init_mode not in ('zero', 'learned', 'boundary'):
            raise ValueError('Invalid init_mode')
        if init_boundaries not in ('both', 'code', 'result', 'none'):
            raise ValueError('Invalid init_boundaries')
        if cell_type not in ('gru', 'rnn'):
            raise ValueError('cell_type must be gru or rnn')
        if rnn_nonlinearity not in ('tanh', 'relu'):
            raise ValueError('rnn_nonlinearity must be tanh or relu')
        feedback_channels = {'none': 0, 'prediction': 1, 'innovation': 1,
                             'reconstruction': 1, 'combined': 2, 'dual_residual': 2}
        if feedback_mode not in feedback_channels:
            raise ValueError(f'Invalid feedback_mode: {feedback_mode}')
        self.cell_type = cell_type
        self.feedback_mode = feedback_mode
        self.feedback_dim = message_dim * feedback_channels[feedback_mode]
        self.detach_feedback = detach_feedback
        self.init_mode = init_mode
        self.init_boundaries = init_boundaries if init_mode == 'boundary' else 'none'
        self.hidden_dim = hidden_dim
        self.explicit_prior = explicit_prior
        self.boundary_masks = boundary_masks
        self.initial = mlp((code_dim + result_dim) * (2 if boundary_masks else 1),
                           hidden_dim, hidden_dim)
        self.initial_shared = nn.Parameter(torch.zeros(hidden_dim))
        # Preserve original GRU parameter names for default checkpoints.
        input_dim = message_dim + self.feedback_dim
        if cell_type == 'gru':
            self.gru = nn.GRUCell(input_dim, hidden_dim)
        else:
            self.rnn = nn.RNNCell(input_dim, hidden_dim, nonlinearity=rnn_nonlinearity)
        self.transition = mlp(hidden_dim, hidden_dim, hidden_dim) if explicit_prior else nn.Identity()
        self.predict = mlp(hidden_dim, message_dim, hidden_dim)
        self.reconstruct = mlp(hidden_dim, message_dim, hidden_dim)
        self.final_code = mlp(hidden_dim, code_dim, hidden_dim)
        self.final_result = mlp(hidden_dim, result_dim, hidden_dim)

    @property
    def cell(self):
        return self.gru if self.cell_type == 'gru' else self.rnn

    def _feedback_input(self, observed, pred, previous_observed, previous_rec):
        """Feedback uses only the current observation and causal estimates.
        Detach only the decoded predictions/reconstructions, not the recurrent state.
        """
        if self.detach_feedback:
            pred, previous_rec = pred.detach(), previous_rec.detach()
        mode = self.feedback_mode
        if mode == 'none':
            return observed
        if mode == 'prediction':
            extra = (pred,)
        elif mode == 'innovation':
            extra = (observed - pred,)
        elif mode == 'reconstruction':
            extra = (previous_rec,)
        elif mode == 'combined':
            extra = (observed - pred, previous_rec)
        else:  # dual_residual
            extra = (observed - pred, previous_observed - previous_rec)
        return torch.cat((observed, *extra), dim=-1)

    def forward(self, x, lengths, c0, r0, *, c0_mask=None, r0_mask=None):
        """x [B,L,D], lengths [B] count prompt + real exchanges, c0/r0 [B,*].
        No final targets enter this forward pass. h[:,t] is AFTER observing x[:,t].
        """
        B, L, _ = x.shape
        lengths = lengths.to(x.device, dtype=torch.long)
        if lengths.shape != (B,) or torch.any((lengths < 1) | (lengths > L)):
            raise ValueError('Each length must be between 1 and L')
        valid = torch.arange(L, device=x.device)[None, :] < lengths[:, None]
        # Ignore arbitrary padded values, including NaNs, in both passes.
        x = torch.where(valid[..., None], x, 0.)
        if self.init_mode == 'learned':
            seed = self.initial_shared[None, :].expand(B, -1)
        elif self.init_boundaries == 'none':
            seed = x.new_zeros(B, self.hidden_dim)
        else:
            c0_mask = torch.isfinite(c0) if c0_mask is None else c0_mask.bool() & torch.isfinite(c0)
            r0_mask = torch.isfinite(r0) if r0_mask is None else r0_mask.bool() & torch.isfinite(r0)
            # Keep the encoder width fixed while hiding both values and availability.
            if self.init_boundaries == 'code':
                r0_mask = torch.zeros_like(r0_mask)
            elif self.init_boundaries == 'result':
                c0_mask = torch.zeros_like(c0_mask)
            c0, r0 = torch.where(c0_mask, c0, 0.), torch.where(r0_mask, r0, 0.)
            initial_input = (c0, r0, c0_mask.to(x.dtype), r0_mask.to(x.dtype)) if self.boundary_masks else (c0, r0)
            seed = torch.tanh(self.initial(torch.cat(initial_input, dim=-1)))
        # Factorized initial boundary encoder; consume prompt once in all variants.
        # No prior prediction/reconstruction exists before the external prompt.
        h = self.cell(torch.cat((x[:, 0], x.new_zeros(B, self.feedback_dim)), dim=-1), seed)
        previous_rec = self.reconstruct(h)
        states, predictions, reconstructions, priors = [h], [], [], []
        for t in range(1, L):
            prior = self.transition(h)
            pred = self.predict(prior)  # computed BEFORE reading x[:,t]
            cell_input = self._feedback_input(x[:, t], pred, x[:, t-1], previous_rec)
            candidate = self.cell(cell_input, prior)
            h = torch.where(valid[:, t, None], candidate, h)
            states.append(h)
            predictions.append(pred)
            previous_rec = self.reconstruct(h)
            reconstructions.append(previous_rec)
            priors.append(prior)
        hs = torch.stack(states, dim=1)
        stack = lambda a, d: torch.stack(a, dim=1) if a else x.new_empty(B, 0, d)
        hf = hs[torch.arange(B, device=x.device), lengths - 1]
        return dict(h=hs, valid=valid, hf=hf,
                    pred=stack(predictions, x.shape[-1]),
                    rec=stack(reconstructions, x.shape[-1]),
                    prior=stack(priors, self.hidden_dim),
                    cf=self.final_code(hf), rf=self.final_result(hf))


def per_run_mean(values, mask):
    # Give each nonempty run equal weight rather than letting long runs dominate.
    counts = mask.sum(1)
    per_run = torch.where(mask, values, 0.).sum(1) / counts.clamp_min(1)
    return per_run.sum() / (counts > 0).sum().clamp_min(1)


def objective(out, x, cf, rf, *, w_pred=1., w_rec=0., w_code=0., w_result=0.,
              w_consistency=0., message_loss='mse', cf_mask=None, rf_mask=None, code_loss='mse'):
    """Set weights to ablate Variant 1, Variant 2, combined, and boundaries.
    Missing boundary components are excluded, rather than supervised as zeros.
    """
    mask = out['valid'][:, 1:]
    target = torch.where(mask[..., None], x[:, 1:].detach(), 0.)
    def dist(a, b):
        if message_loss == 'cosine':
            return 1 - F.cosine_similarity(a, b, dim=-1)
        if message_loss == 'mse':
            return (a - b).square().mean(-1)
        raise ValueError('Invalid message_loss')
    def boundary_dist(prediction, target, available, reduction='mse'):
        available = torch.isfinite(target) if available is None else available.bool() & torch.isfinite(target)
        safe_target = torch.where(available, target, 0.)
        errors = (prediction - safe_target).square()
        if reduction == 'squared_l2':
            observed = available.any(1)
            per_run = torch.where(available, errors, 0.).sum(1)
            return per_run.sum() / observed.sum().clamp_min(1)
        if reduction != 'mse':
            raise ValueError('Invalid code_loss')
        return per_run_mean(errors, available)
    losses = dict(pred=per_run_mean(dist(out['pred'], target), mask),
                  rec=per_run_mean(dist(out['rec'], target), mask),
                  code=boundary_dist(out['cf'], cf, cf_mask, code_loss),
                  result=boundary_dist(out['rf'], rf, rf_mask),
                  consistency=per_run_mean((out['prior'] - out['h'][:, 1:].detach()).square().mean(-1), mask))
    weights = dict(pred=w_pred, rec=w_rec, code=w_code, result=w_result,
                   consistency=w_consistency)
    total = sum(weights[k] * v for k, v in losses.items())
    return total, losses


def smoke_test():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    B, L, D, C, R = 4, 7, 32, 5, 8
    lengths = torch.tensor([7, 4, 2, 1])
    x = torch.randn(B, L, D)
    c0, r0, cf, rf = (torch.randn(B, n) for n in (C, R, C, R))
    for mode in ('zero', 'learned', 'boundary'):
        for prior in (False, True):
            model = AgentStateModel(D, C, R, 16, mode, prior)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            out = model(x, lengths, c0, r0)
            loss, _ = objective(out, x, cf, rf, w_rec=.3, w_code=.2, w_result=.2,
                                w_consistency=.1 if prior else 0.)
            opt.zero_grad(); loss.backward()
            assert torch.isfinite(loss)
            if mode == 'boundary':
                assert model.initial[0].weight.grad.abs().sum() > 0
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            with torch.no_grad():
                # Padding changes cannot alter final hidden state or the loss.
                a = model(x, lengths, c0, r0)
                xp = torch.where(a['valid'][..., None], x, torch.randn_like(x))
                b = model(xp, lengths, c0, r0)
                assert torch.allclose(a['hf'], b['hf'])
                assert torch.allclose(objective(a,x,cf,rf)[0], objective(b,xp,cf,rf)[0])
                # Future observation cannot alter a prior prediction.
                xp = x.clone(); xp[:, 2:] += 10
                b = model(xp, lengths, c0, r0)
                assert torch.allclose(a['pred'][:, :2], b['pred'][:, :2])
                # A separate forward pass on an unpadded run matches its batched state.
                for i,n in enumerate(lengths.tolist()):
                    one = model(x[i:i+1,:n], lengths[i:i+1], c0[i:i+1], r0[i:i+1])
                    assert torch.allclose(a['hf'][i], one['hf'][0], atol=1e-6)
            print(f'{mode:8s} explicit_prior={prior!s:5s}: PASS, loss={loss.item():.4f}')
    print('Original initialization and transition checks passed.')
    # Additional recurrent-cell and feedback ablations, including detached feedback.
    for cell in ('gru', 'rnn'):
        for nonlinearity in (('tanh', 'relu') if cell == 'rnn' else ('tanh',)):
            for feedback in ('none', 'prediction', 'innovation', 'reconstruction', 'combined', 'dual_residual'):
                for prior in (False, True):
                    for detach in (False, True):
                        model = AgentStateModel(D, C, R, 16, explicit_prior=prior,
                                                cell_type=cell, rnn_nonlinearity=nonlinearity,
                                                feedback_mode=feedback, detach_feedback=detach)
                        out = model(x, lengths, c0, r0)
                        loss, _ = objective(out, x, cf, rf, w_rec=.3, w_code=.2, w_result=.2)
                        loss.backward()
                        assert torch.isfinite(loss)
                        assert model.cell.weight_hh.grad is not None
                        assert model.cell.weight_hh.grad.abs().sum() > 0
                        assert model.initial[0].weight.grad.abs().sum() > 0
                        with torch.no_grad():
                            xp = torch.where(out['valid'][..., None], x, torch.randn_like(x))
                            b = model(xp, lengths, c0, r0)
                            assert torch.allclose(out['hf'], b['hf'])
                            assert torch.allclose(loss, objective(b, xp, cf, rf, w_rec=.3, w_code=.2, w_result=.2)[0])
                            xp = x.clone(); xp[:, 2:] += 10
                            b = model(xp, lengths, c0, r0)
                            assert torch.allclose(out['h'][:, :2], b['h'][:, :2])
                            assert torch.allclose(out['pred'][:, :2], b['pred'][:, :2])
                            for i, n in enumerate(lengths.tolist()):
                                one = model(x[i:i+1, :n], lengths[i:i+1], c0[i:i+1], r0[i:i+1])
                                assert torch.allclose(out['hf'][i], one['hf'][0], atol=2e-6)
                            # Prompt-only batch must have empty exchange predictions.
                            one = model(x[:, :1], torch.ones(B, dtype=torch.long), c0, r0)
                            assert one['pred'].shape == (B, 0, D)
                            assert torch.isfinite(objective(one, x[:, :1], cf, rf)[0])
                print(f'{cell:3s}/{nonlinearity:4s} feedback={feedback:14s}: PASS (4 configurations)')
    print('All 78 synthetic configurations passed.')


if __name__ == '__main__':
    smoke_test()
