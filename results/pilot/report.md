# Stremm pilot evaluation

Runs: 1070 over 10 seeds. Synthetic SEA streams only, 8,000 items, drift at item 3,000 (theta 8 to 4). Shadow training is synchronous in the harness, so T_t is zero and delays are in stream items. Pilot settings (delta 0.1, n = 1,000, R = 1.5) differ from the PRD defaults because an 8,000-item stream cannot supply about 2,800 validation labels per decision. Intervals are 95% bootstrap CIs over seeds. These are pilot results on one synthetic benchmark and are not evidence about real streams.

Recovery = items after the drift until windowed accuracy (200 items) regains 95% of the pre-drift level; censored runs never recovered and are counted at the remaining stream length.

## Scenario: abrupt

| system | seeds | accuracy overall | accuracy last 1000 | recovery items, median (censored) | jobs | promotions | train items |
|---|---|---|---|---|---|---|---|
| static_lr | 10 | 0.778 [0.776, 0.780] | 0.709 [0.702, 0.716] | 5000 (10/10) | 0.00 | 0.00 | 0 |
| periodic_lr | 10 | 0.856 [0.853, 0.858] | 0.854 [0.845, 0.864] | 1170 (0/10) | 8.00 | 8.00 | 6971 |
| detector_retrain_lr | 10 | 0.834 [0.829, 0.840] | 0.801 [0.789, 0.815] | 1704 (1/10) | 1.10 | 1.10 | 962 |
| stremm_drift_only_lr | 10 | 0.814 [0.809, 0.818] | 0.848 [0.830, 0.864] | 3328 (0/10) | 1.90 | 1.00 | 1668 |
| stremm_composite_lr | 10 | 0.823 [0.814, 0.832] | 0.853 [0.838, 0.867] | 3241 (0/10) | 1.60 | 1.00 | 1407 |
| static_ht | 10 | 0.783 [0.781, 0.785] | 0.722 [0.713, 0.731] | 5000 (10/10) | 0.00 | 0.00 | 0 |
| native_ht | 10 | 0.844 [0.841, 0.847] | 0.869 [0.862, 0.876] | 603 (0/10) | 0.00 | 0.00 | 0 |
| native_hat | 10 | 0.843 [0.833, 0.854] | 0.865 [0.854, 0.877] | 724 (0/10) | 0.00 | 0.00 | 0 |
| stremm_composite_ht | 10 | 0.783 [0.781, 0.785] | 0.722 [0.713, 0.731] | 5000 (10/10) | 3.00 | 0.00 | 2397 |
| stremm_composite_ht_fresh | 10 | 0.811 [0.796, 0.826] | 0.805 [0.768, 0.841] | 3396 (4/10) | 2.00 | 0.60 | 1598 |
| periodic_ht_fresh | 10 | 0.843 [0.841, 0.846] | 0.837 [0.831, 0.844] | 1180 (0/10) | 8.00 | 8.00 | 6392 |
| detector_retrain_ht_fresh | 10 | 0.849 [0.840, 0.857] | 0.837 [0.816, 0.854] | 630 (0/10) | 1.10 | 1.10 | 879 |
| stremm_composite_lr_onset | 10 | 0.849 [0.843, 0.853] | 0.865 [0.851, 0.876] | 1686 (0/10) | 1.00 | 1.00 | 575 |
| stremm_composite_ht_fresh_onset | 10 | 0.848 [0.842, 0.854] | 0.873 [0.862, 0.885] | 1654 (0/10) | 1.00 | 1.00 | 559 |
| detector_retrain_lr_onset | 10 | 0.871 [0.865, 0.876] | 0.865 [0.852, 0.875] | 564 (0/10) | 1.10 | 1.10 | 594 |
| detector_retrain_ht_fresh_onset | 10 | 0.869 [0.863, 0.876] | 0.871 [0.861, 0.883] | 547 (0/10) | 1.10 | 1.10 | 609 |

## Scenario: gradual

| system | seeds | accuracy overall | accuracy last 1000 | recovery items, median (censored) | jobs | promotions | train items |
|---|---|---|---|---|---|---|---|
| static_lr | 10 | 0.789 [0.787, 0.792] | 0.709 [0.702, 0.716] | 199 (1/10) | 0.00 | 0.00 | 0 |
| periodic_lr | 10 | 0.863 [0.859, 0.867] | 0.855 [0.846, 0.866] | 199 (0/10) | 8.00 | 8.00 | 6971 |
| detector_retrain_lr | 10 | 0.836 [0.826, 0.847] | 0.799 [0.778, 0.824] | 199 (1/10) | 1.10 | 1.10 | 963 |
| stremm_drift_only_lr | 10 | 0.821 [0.814, 0.829] | 0.861 [0.854, 0.869] | 199 (0/10) | 1.90 | 1.00 | 1671 |
| stremm_composite_lr | 10 | 0.826 [0.818, 0.835] | 0.857 [0.843, 0.868] | 199 (0/10) | 1.60 | 1.00 | 1407 |
| static_ht | 10 | 0.792 [0.790, 0.794] | 0.722 [0.713, 0.731] | 199 (1/10) | 0.00 | 0.00 | 0 |
| native_ht | 10 | 0.836 [0.834, 0.839] | 0.854 [0.847, 0.861] | 199 (0/10) | 0.00 | 0.00 | 0 |
| native_hat | 10 | 0.844 [0.835, 0.850] | 0.869 [0.858, 0.878] | 199 (0/10) | 0.00 | 0.00 | 0 |
| stremm_composite_ht | 10 | 0.792 [0.790, 0.794] | 0.722 [0.713, 0.731] | 199 (1/10) | 2.60 | 0.00 | 2077 |
| stremm_composite_ht_fresh | 10 | 0.823 [0.809, 0.835] | 0.829 [0.792, 0.859] | 199 (0/10) | 1.70 | 0.80 | 1358 |
| periodic_ht_fresh | 10 | 0.855 [0.851, 0.858] | 0.837 [0.831, 0.844] | 199 (0/10) | 8.00 | 8.00 | 6392 |
| detector_retrain_ht_fresh | 10 | 0.842 [0.831, 0.854] | 0.819 [0.795, 0.843] | 199 (0/10) | 1.10 | 1.10 | 879 |
| stremm_composite_lr_onset | 10 | 0.829 [0.820, 0.837] | 0.855 [0.840, 0.868] | 199 (0/10) | 1.50 | 1.00 | 1221 |
| stremm_composite_ht_fresh_onset | 10 | 0.822 [0.808, 0.835] | 0.827 [0.791, 0.857] | 199 (0/10) | 1.70 | 0.80 | 1248 |
| detector_retrain_lr_onset | 10 | 0.843 [0.832, 0.854] | 0.812 [0.789, 0.836] | 199 (0/10) | 1.10 | 1.10 | 759 |
| detector_retrain_ht_fresh_onset | 10 | 0.847 [0.837, 0.856] | 0.826 [0.806, 0.845] | 199 (0/10) | 1.10 | 1.10 | 699 |

## Scenario: recurring

| system | seeds | accuracy overall | accuracy last 1000 | recovery items, median (censored) | jobs | promotions | train items |
|---|---|---|---|---|---|---|---|
| static_lr | 10 | 0.834 [0.831, 0.837] | 0.884 [0.877, 0.891] | 2634 (0/10) | 0.00 | 0.00 | 0 |
| periodic_lr | 10 | 0.841 [0.839, 0.844] | 0.876 [0.868, 0.884] | 692 (0/10) | 8.00 | 8.00 | 6971 |
| detector_retrain_lr | 10 | 0.828 [0.824, 0.832] | 0.810 [0.795, 0.828] | 1302 (1/10) | 1.30 | 1.30 | 1133 |
| stremm_drift_only_lr | 10 | 0.828 [0.814, 0.837] | 0.866 [0.825, 0.891] | 2634 (0/10) | 3.10 | 0.10 | 2724 |
| stremm_composite_lr | 10 | 0.832 [0.827, 0.837] | 0.874 [0.849, 0.891] | 2633 (0/10) | 2.80 | 0.10 | 2461 |
| static_ht | 10 | 0.830 [0.827, 0.833] | 0.872 [0.864, 0.879] | 2626 (0/10) | 0.00 | 0.00 | 0 |
| native_ht | 10 | 0.821 [0.819, 0.823] | 0.814 [0.802, 0.825] | 564 (0/10) | 0.00 | 0.00 | 0 |
| native_hat | 10 | 0.821 [0.814, 0.829] | 0.821 [0.805, 0.837] | 468 (0/10) | 0.00 | 0.00 | 0 |
| stremm_composite_ht | 10 | 0.830 [0.827, 0.833] | 0.872 [0.864, 0.879] | 2626 (0/10) | 2.90 | 0.00 | 2317 |
| stremm_composite_ht_fresh | 10 | 0.821 [0.808, 0.832] | 0.838 [0.787, 0.877] | 2612 (0/10) | 3.00 | 0.20 | 2397 |
| periodic_ht_fresh | 10 | 0.833 [0.831, 0.836] | 0.866 [0.858, 0.873] | 648 (0/10) | 8.00 | 8.00 | 6392 |
| detector_retrain_ht_fresh | 10 | 0.824 [0.813, 0.833] | 0.798 [0.771, 0.825] | 626 (0/10) | 1.90 | 1.90 | 1518 |
| stremm_composite_lr_onset | 10 | 0.797 [0.789, 0.805] | 0.734 [0.705, 0.769] | 1680 (0/10) | 3.00 | 0.90 | 2177 |
| stremm_composite_ht_fresh_onset | 10 | 0.785 [0.772, 0.799] | 0.713 [0.669, 0.765] | 1696 (0/10) | 3.00 | 0.90 | 1877 |
| detector_retrain_lr_onset | 10 | 0.850 [0.843, 0.856] | 0.844 [0.814, 0.872] | 556 (0/10) | 2.30 | 2.30 | 1421 |
| detector_retrain_ht_fresh_onset | 10 | 0.841 [0.833, 0.849] | 0.823 [0.809, 0.836] | 536 (0/10) | 2.10 | 2.10 | 1008 |

## Scenario: none

| system | seeds | accuracy overall | accuracy last 1000 | jobs | promotions | train items |
|---|---|---|---|---|---|---|
| static_lr | 10 | 0.890 [0.886, 0.894] | 0.884 [0.877, 0.891] | 0.00 | 0.00 | 0 |
| periodic_lr | 10 | 0.887 [0.884, 0.890] | 0.880 [0.872, 0.888] | 8.00 | 8.00 | 6971 |
| detector_retrain_lr | 10 | 0.890 [0.887, 0.894] | 0.885 [0.878, 0.891] | 0.10 | 0.10 | 86 |
| stremm_drift_only_lr | 10 | 0.890 [0.886, 0.894] | 0.884 [0.877, 0.891] | 0.30 | 0.00 | 263 |
| stremm_composite_lr | 10 | 0.890 [0.886, 0.894] | 0.884 [0.877, 0.891] | 0.00 | 0.00 | 0 |
| static_ht | 10 | 0.877 [0.874, 0.881] | 0.872 [0.864, 0.879] | 0.00 | 0.00 | 0 |
| native_ht | 10 | 0.862 [0.858, 0.866] | 0.866 [0.859, 0.872] | 0.00 | 0.00 | 0 |
| native_hat | 10 | 0.863 [0.861, 0.864] | 0.864 [0.857, 0.870] | 0.00 | 0.00 | 0 |
| stremm_composite_ht | 10 | 0.877 [0.874, 0.881] | 0.872 [0.864, 0.879] | 0.00 | 0.00 | 0 |
| stremm_composite_ht_fresh | 10 | 0.877 [0.874, 0.881] | 0.872 [0.864, 0.879] | 0.00 | 0.00 | 0 |
| periodic_ht_fresh | 10 | 0.875 [0.872, 0.877] | 0.866 [0.858, 0.873] | 8.00 | 8.00 | 6392 |
| detector_retrain_ht_fresh | 10 | 0.878 [0.875, 0.881] | 0.873 [0.865, 0.880] | 0.10 | 0.10 | 80 |
| stremm_composite_lr_onset | 10 | 0.890 [0.886, 0.894] | 0.884 [0.877, 0.891] | 0.00 | 0.00 | 0 |
| stremm_composite_ht_fresh_onset | 10 | 0.877 [0.874, 0.881] | 0.872 [0.864, 0.879] | 0.00 | 0.00 | 0 |
| detector_retrain_lr_onset | 10 | 0.890 [0.886, 0.894] | 0.884 [0.877, 0.891] | 0.10 | 0.10 | 48 |
| detector_retrain_ht_fresh_onset | 10 | 0.878 [0.875, 0.881] | 0.873 [0.865, 0.880] | 0.10 | 0.10 | 80 |

## Scenario: abrupt_delay

| system | seeds | accuracy overall | accuracy last 1000 | recovery items, median (censored) | jobs | promotions | train items |
|---|---|---|---|---|---|---|---|
| static_lr | 10 | 0.778 [0.776, 0.780] | 0.709 [0.702, 0.716] | 5000 (10/10) | 0.00 | 0.00 | 0 |
| periodic_lr | 10 | 0.857 [0.855, 0.860] | 0.855 [0.847, 0.863] | 1146 (0/10) | 8.00 | 8.00 | 6193 |
| detector_retrain_lr | 10 | 0.840 [0.829, 0.853] | 0.817 [0.797, 0.838] | 940 (1/10) | 1.00 | 1.00 | 784 |
| stremm_drift_only_lr | 10 | 0.820 [0.812, 0.830] | 0.861 [0.849, 0.873] | 3388 (0/10) | 1.70 | 1.00 | 1335 |
| stremm_composite_lr | 10 | 0.825 [0.815, 0.834] | 0.856 [0.843, 0.870] | 2811 (0/10) | 1.50 | 1.00 | 1176 |
| static_ht | 10 | 0.783 [0.781, 0.785] | 0.722 [0.713, 0.731] | 5000 (10/10) | 0.00 | 0.00 | 0 |
| native_ht | 10 | 0.843 [0.840, 0.847] | 0.868 [0.861, 0.876] | 792 (0/10) | 0.00 | 0.00 | 0 |
| native_hat | 10 | 0.845 [0.836, 0.854] | 0.869 [0.855, 0.880] | 702 (0/10) | 0.00 | 0.00 | 0 |
| stremm_composite_ht | 10 | 0.783 [0.781, 0.785] | 0.722 [0.713, 0.731] | 5000 (10/10) | 2.80 | 0.00 | 1965 |
| stremm_composite_ht_fresh | 10 | 0.823 [0.806, 0.839] | 0.831 [0.794, 0.865] | 1979 (2/10) | 1.60 | 0.80 | 1124 |
| periodic_ht_fresh | 10 | 0.843 [0.841, 0.845] | 0.836 [0.831, 0.842] | 1173 (0/10) | 8.00 | 8.00 | 5600 |
| detector_retrain_ht_fresh | 10 | 0.844 [0.834, 0.852] | 0.831 [0.816, 0.844] | 838 (0/10) | 1.30 | 1.30 | 912 |
| stremm_composite_lr_onset | 10 | 0.839 [0.830, 0.847] | 0.869 [0.857, 0.880] | 1856 (0/10) | 1.20 | 1.00 | 707 |
| stremm_composite_ht_fresh_onset | 10 | 0.806 [0.792, 0.822] | 0.798 [0.760, 0.837] | 4256 (4/10) | 2.00 | 0.60 | 1246 |
| detector_retrain_lr_onset | 10 | 0.863 [0.855, 0.870] | 0.856 [0.846, 0.867] | 741 (0/10) | 1.10 | 1.10 | 563 |
| detector_retrain_ht_fresh_onset | 10 | 0.848 [0.839, 0.858] | 0.835 [0.823, 0.846] | 748 (0/10) | 1.40 | 1.40 | 702 |

## Ablations: abrupt (base = stremm_composite_lr)

| ablation | seeds | d accuracy vs base (pp) | jobs | promotions | train items | Holm p |
|---|---|---|---|---|---|---|
| stremm_gate_off | 10 | 0.63 [-0.20, 1.37] | 4.00 | 1.00 | 2924 | 0.916 |
| stremm_label_free | 10 | -4.45 [-5.26, -3.69] | 0.00 | 0.00 | 0 | 0.018 |
| stremm_k1 | 10 | -0.27 [-1.34, 0.70] | 2.20 | 0.90 | 1930 | 1.000 |
| stremm_no_bound | 10 | 0.30 [-0.02, 0.73] | 1.00 | 1.00 | 877 | 0.938 |
| stremm_no_delta_replay | 10 | 0.00 [0.00, 0.00] | 1.60 | 1.00 | 1407 | 1.000 |
| stremm_no_replay | 10 | 0.02 [-0.21, 0.26] | 1.60 | 1.00 | 1278 | 1.000 |
| stremm_block_bootstrap | 10 | 0.30 [-0.02, 0.73] | 1.00 | 1.00 | 877 | 0.938 |
| stremm_fixed_delta | 10 | 0.18 [0.00, 0.53] | 1.50 | 1.00 | 1318 | 1.000 |
| stremm_no_cooldown | 10 | 0.56 [0.27, 0.85] | 1.60 | 1.00 | 1407 | 0.250 |
| *stremm_composite_lr (base)* | 10 | 0 | 1.60 | 1.00 | 1407 | |

## Ablations: none (base = stremm_composite_lr)

| ablation | seeds | d accuracy vs base (pp) | jobs | promotions | train items | Holm p |
|---|---|---|---|---|---|---|
| stremm_gate_off | 10 | 0.00 [0.00, 0.00] | 4.00 | 0.00 | 2926 | 1.000 |
| stremm_label_free | 10 | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0 | 1.000 |
| stremm_k1 | 10 | 0.00 [0.00, 0.00] | 0.20 | 0.00 | 174 | 1.000 |
| stremm_no_bound | 10 | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0 | 1.000 |
| stremm_no_delta_replay | 10 | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0 | 1.000 |
| stremm_no_replay | 10 | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0 | 1.000 |
| stremm_block_bootstrap | 10 | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0 | 1.000 |
| stremm_fixed_delta | 10 | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0 | 1.000 |
| stremm_no_cooldown | 10 | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0 | 1.000 |
| *stremm_composite_lr (base)* | 10 | 0 | 0.00 | 0.00 | 0 | |

## Ablations: recurring (base = stremm_composite_lr)

| ablation | seeds | d accuracy vs base (pp) | jobs | promotions | train items | Holm p |
|---|---|---|---|---|---|---|
| stremm_gate_off | 10 | 0.23 [0.00, 0.68] | 4.00 | 0.00 | 2926 | 1.000 |
| stremm_label_free | 10 | 0.23 [0.00, 0.68] | 0.00 | 0.00 | 0 | 1.000 |
| stremm_k1 | 10 | -3.65 [-5.56, -1.85] | 3.00 | 1.00 | 2632 | 0.055 |
| stremm_no_bound | 10 | -1.90 [-2.39, -1.36] | 1.20 | 1.20 | 1047 | 0.035 |
| stremm_no_delta_replay | 10 | 0.00 [0.00, 0.00] | 2.80 | 0.10 | 2461 | 1.000 |
| stremm_no_replay | 10 | -1.39 [-2.43, -0.41] | 2.60 | 0.50 | 2077 | 0.312 |
| stremm_block_bootstrap | 10 | -1.90 [-2.39, -1.36] | 1.20 | 1.20 | 1047 | 0.035 |
| stremm_fixed_delta | 10 | -1.22 [-2.19, -0.33] | 2.40 | 0.50 | 2108 | 0.500 |
| stremm_no_cooldown | 10 | -3.24 [-5.19, -1.38] | 3.40 | 0.90 | 2992 | 0.188 |
| *stremm_composite_lr (base)* | 10 | 0 | 2.80 | 0.10 | 2461 | |

## Design changes after the first pilot (paired, same seeds)

| variant | vs | scenario | d accuracy (pp) | recovery median: variant vs reference | jobs | promotions | Holm p |
|---|---|---|---|---|---|---|---|
| stremm_composite_ht_fresh | stremm_composite_ht | abrupt | 2.81 [1.28, 4.31] | 3396 vs 5000 | 2.00 vs 3.00 | 0.60 vs 0.00 | 0.281 |
| stremm_composite_ht_fresh | stremm_composite_ht | gradual | 3.07 [1.79, 4.28] | 199 vs 199 | 1.70 vs 2.60 | 0.80 vs 0.00 | 0.102 |
| stremm_composite_ht_fresh | stremm_composite_ht | recurring | -0.89 [-2.05, 0.00] | 2612 vs 2626 | 3.00 vs 2.90 | 0.20 vs 0.00 | 1.000 |
| stremm_composite_ht_fresh | stremm_composite_ht | none | 0.00 [0.00, 0.00] | n/a | 0.00 vs 0.00 | 0.00 vs 0.00 | 1.000 |
| stremm_composite_ht_fresh | stremm_composite_ht | abrupt_delay | 4.04 [2.36, 5.64] | 1979 vs 5000 | 1.60 vs 2.80 | 0.80 vs 0.00 | 0.102 |
| stremm_composite_lr_onset | stremm_composite_lr | abrupt | 2.58 [1.75, 3.36] | 1686 vs 3241 | 1.00 vs 1.60 | 1.00 vs 1.00 | 0.029 |
| stremm_composite_lr_onset | stremm_composite_lr | gradual | 0.25 [0.00, 0.60] | 199 vs 199 | 1.50 vs 1.60 | 1.00 vs 1.00 | 1.000 |
| stremm_composite_lr_onset | stremm_composite_lr | recurring | -3.53 [-4.44, -2.47] | 1680 vs 2633 | 3.00 vs 2.80 | 0.90 vs 0.10 | 0.055 |
| stremm_composite_lr_onset | stremm_composite_lr | none | 0.00 [0.00, 0.00] | n/a | 0.00 vs 0.00 | 0.00 vs 0.00 | 1.000 |
| stremm_composite_lr_onset | stremm_composite_lr | abrupt_delay | 1.48 [0.50, 2.48] | 1856 vs 2811 | 1.20 vs 1.50 | 1.00 vs 1.00 | 0.375 |
| stremm_composite_ht_fresh_onset | stremm_composite_ht_fresh | abrupt | 3.71 [1.78, 5.57] | 1654 vs 3396 | 1.00 vs 2.00 | 1.00 vs 0.60 | 0.129 |
| stremm_composite_ht_fresh_onset | stremm_composite_ht_fresh | gradual | -0.04 [-0.32, 0.17] | 199 vs 199 | 1.70 vs 1.70 | 0.80 vs 0.80 | 1.000 |
| stremm_composite_ht_fresh_onset | stremm_composite_ht_fresh | recurring | -3.67 [-5.18, -1.96] | 1696 vs 2612 | 3.00 vs 3.00 | 0.90 vs 0.20 | 0.156 |
| stremm_composite_ht_fresh_onset | stremm_composite_ht_fresh | none | 0.00 [0.00, 0.00] | n/a | 0.00 vs 0.00 | 0.00 vs 0.00 | 1.000 |
| stremm_composite_ht_fresh_onset | stremm_composite_ht_fresh | abrupt_delay | -1.67 [-3.35, -0.13] | 4256 vs 1979 | 2.00 vs 1.60 | 0.60 vs 0.80 | 0.875 |

## Prediction checks

| id | prediction (pilot threshold) | measured | status |
|---|---|---|---|
| P1 | recovery within 10% of the best specialised learner | stremm_composite_ht median 5000 items (10/10 censored), ratio 8.29; stremm_composite_ht_fresh median 3396 items (4/10 censored), ratio 5.63; stremm_composite_ht_fresh_onset median 1654 items (0/10 censored), ratio 2.74; best native 603 (native_ht 603, native_hat 724) | refuted (pilot, best variant) |
| P2 | gating cuts jobs by >= 50% with < 1 pp accuracy loss (no-drift) | jobs 0.00 vs 4.00 gate-off (cut 100%); accuracy of gated minus gate-off -0.00 pp | supported (pilot) |
| P3 | composite gate wastes fewer jobs than drift-only and S has AUC >= 0.70 | wasted jobs per run 0.88 vs 1.16 (n=50); AUC 0.44 over 75 triggers (31 accepted) | refuted (pilot) |
| P6 | false-promotion rate near delta = 0.1 on weakly dependent no-drift streams, above delta under strong dependence | runs with a promotion: stremm_composite_lr 0/10 = 0.00 [0.00, 0.28]; stremm_block_bootstrap 0/10 = 0.00 [0.00, 0.28]; stremm_no_bound 0/10 = 0.00 [0.00, 0.28]; stremm_fixed_delta 0/10 = 0.00 [0.00, 0.28]. Strong temporal dependence was not tested | inconclusive (pilot) |
| P4 | p99 latency within 20% of idle during update | measured by `benchmarks/swap_latency.py` (not in this report) | see README |
| P5 | non-incremental model, non-tabular stream | no non-tabular stream was run (no network access in the pilot environment) | not tested |
