# Counterfactual Prototype Variant Summary

## Final recommendation

Current best variant:

`residual_rank_counterfactual_case_proto_eventmeta_qg_plus_l200`

Core design:

- TCN residual rank backbone
- Counterfactual retrieval compressed into low-dimensional prototype features
- Event metadata features
- Quality gate: low-quality rows fall back to compact event-memory features
- Extra retrieval reliability features:
  - disagreement
  - entropy
  - sign conflict
  - confidence gaps
  - edge / uncertainty summaries

## Variant progression

| Variant | Main idea | Walk-forward scope_all delta | Walk-forward scope_event delta | Frozen 2024 scope_all delta | Note |
|:--|:--|--:|--:|--:|:--|
| `gate_full` | Heavy case-token encoder + retrieval gate | `0.000000` | `0.000000` | `0.000000` | Failed to learn; lambda collapsed to 0 |
| `proto_tcn` | Prototype retrieval features + TCN | `+0.000680` | `+0.004834` | `+0.000501` | First successful positive version |
| `proto_qg` | Add quality gate | `+0.001013` | `+0.005284` | `+0.000609` | Clear improvement over `proto_tcn` |
| `proto_qg_plus` | Add retrieval uncertainty / disagreement features | `+0.001038` | `+0.005433` | `+0.000617` | Best overall |
| `proto_qg_plus_eventscope` | Activate only on `scope_event` | `+0.000953` | `+0.004619` | `+0.000425` | Worse than `qg_plus` |
| `proto_dynpatch` | Replace TCN with dynamic PatchTST | `+0.000012` | `-0.000591` | `-0.000601` | Did not convert validation gains into final gains |

## Best variant details

Variant:

`residual_rank_counterfactual_case_proto_eventmeta_qg_plus_l200`

Walk-forward:

- `scope_all`: `delta_rankic_mean = +0.001038`, `nw_p = 0.007362`
- `scope_event`: `delta_rankic_mean = +0.005433`, `nw_p = 0.028552`

Frozen 2024:

- `scope_all`: `delta_rankic_mean = +0.000617`, `nw_p = 0.247717`
- `scope_event`: `delta_rankic_mean = +0.004191`, `nw_p = 0.318771`

Interpretation:

- In walk-forward evaluation, the prototype route is materially better than the heavy case-token route.
- Quality gating is a real contributor, not noise.
- Retrieval uncertainty features add a smaller but consistent extra lift.
- Out-of-sample frozen 2024 direction remains positive, but statistical strength is still limited.

## Engineering takeaway

What worked:

- Replacing online case-token retrieval with offline cached shards
- Converting retrieved case tokens into structured prototype features
- Keeping the backbone simple and stable
- Gating retrieval-driven context by sample quality

What did not work:

- Heavy counterfactual case-token transformer as the main modeling path
- Retrieval-gate-heavy fusion
- Stronger time-series backbone without improving feature quality
- Restricting activation only to `scope_event`

## Files

- `results/csi300/counterfactual_proto_variant_summary.csv`
- `results/csi300/residual_rank_counterfactual_case_proto_eventmeta_qg_plus_l200_eval_h5.csv`
- `results/csi300/residual_rank_counterfactual_case_proto_eventmeta_qg_plus_l200_frozen_2024_h5.csv`
