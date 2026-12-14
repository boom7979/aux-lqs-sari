# Added mechanisms

## Aux

A shared three-layer token-wise MLP feeds three branches that predict a center logit, normalized width/height, and sub-cell x/y offsets. Each branch uses a hidden linear layer and ReLU before its output layer. Size and offset outputs are sigmoid activated. At hidden dimension 256, the head adds 396,037 learnable parameters. Offset supervision is used during training; offsets do not update decoder reference centers. Center and size predictions are also used during inference.

GT centers are assigned to the level where the object's maximum side is closest to two grid cells. Each assigned center cell receives a binary target of 1. At collisions, the later target overwrites size and offset values. The center objective is binary focal loss with alpha 0.25 and gamma 2, averaged over all batch/token positions. Size and offset losses are mean L1 over assigned cells. Spatial loss weights are 0.1 each in the reference recipe. Empty positive sets yield graph-connected zero size/offset losses. The location objective includes every flattened position; [integration conventions](INTEGRATION.md) specify the padding and coordinate requirements.

## LQS

Let c be the maximum encoder class logit and l be the spatial center logit. The score is:

```text
score = 0.5 * sigmoid(c) + 0.5 * sigmoid(l)
```

Invalid padded positions are masked before deterministic top-K selection. The detector retains its existing query budget. The requested K is capped at N; padding validity is checked against that capped budget. When scores tie at the top-K boundary, selection order can depend on the runtime.

## SARI

Selected size predictions p map to a bounded prior:

```text
prior = 0.01 + 0.14 * p
wh_after = 0.5 * wh_before + 0.5 * prior
xy_after = xy_before
```

The dimension branch is supervised by GT widths/heights normalized by the input image width/height. Its output is then transformed into an initialization prior rather than used as a direct width/height reconstruction. Expanding the blend gives:

```text
wh_after = 0.5 * wh_before + 0.005 + 0.07 * p[I]
```

The fixed mapping bounds the prior to [0.01, 0.15]. The candidate-dependent term varies with the selected position's dimension prediction; the original-size term retains the proposal head's scale information. The blended reference dimensions are not restricted to that prior interval. The decoder subsequently refines the initialized boxes.

The input references are normalized encoder-regressed boxes. SARI updates widths/heights while preserving centers. Detach the inherited proposal boxes **before** SARI, leaving the predicted-size path differentiable. Gather and detach inherited query content with the same selected indices; retain the full enhanced memory as decoder Key / Value. LQS and SARI add no learnable parameters.

## Inherited components

Backbone, encoder, dynamic counting/query budgets, feature enhancement, decoder, Hungarian matching, and deformable-attention operators belong to the separately obtained detector. They are provided by DQ-DETR and its external dependencies.

## Implementation mapping

| Mechanism | Public implementation | Module configuration |
| --- | --- | --- |
| Spatial auxiliary supervision Aux | `ScaleLocationHead` and `SpatialAuxLoss` | `../configs/aux_only.py` and higher variants |
| Location-guided query selection LQS | `LQSQueryGenerator` | `../configs/aux_lqs.py` and `../configs/full.py` |
| Scale-aware reference initialization SARI | `ScaleAwareRefInit` | `../configs/full.py` |
| Wiring helper | `QueryConstructionAdapter` | All four variants |
