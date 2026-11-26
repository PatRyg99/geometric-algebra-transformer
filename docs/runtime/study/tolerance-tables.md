# Tolerance study measurements

Final native comparison uses 31 alternating pairs; the prior comparison uses 21. 10,000 paired-median bootstrap resamples. 

## Complete AB-GATr, native Qualcomm reference

| MV/scalars | Phase | Reference ms | Candidate ms | Paired speedup × [95% CI] | Tolerance passed |
| --- | --- | --- | --- | --- | --- |
| 8/32 | inference | 215.13 | 133.72 | 1.603 [1.587, 1.618] | True |
| 8/32 | forward | 237.84 | 147.76 | 1.621 [1.605, 1.634] | True |
| 8/32 | backward | 421.47 | 219.16 | 1.920 [1.870, 1.955] | True |
| 8/32 | train | 681.73 | 382.73 | 1.759 [1.742, 1.784] | True |
| 16/64 | inference | 215.24 | 136.90 | 1.584 [1.571, 1.601] | True |
| 16/64 | forward | 235.21 | 146.79 | 1.602 [1.590, 1.621] | True |
| 16/64 | backward | 428.86 | 223.38 | 1.940 [1.896, 1.964] | True |
| 16/64 | train | 660.58 | 369.31 | 1.779 [1.767, 1.805] | True |
| 32/128 | inference | 209.34 | 134.09 | 1.563 [1.554, 1.570] | True |
| 32/128 | forward | 230.09 | 147.09 | 1.566 [1.561, 1.577] | True |
| 32/128 | backward | 405.45 | 214.57 | 1.894 [1.873, 1.916] | True |
| 32/128 | train | 665.43 | 377.37 | 1.755 [1.728, 1.788] | True |

## Complete AB-GATr, prior implementation reference

| Variant | MV/scalars | Phase | Reference ms | Candidate ms | Paired speedup × [95% CI] | Tolerance passed |
| --- | --- | --- | --- | --- | --- | --- |
| A/A | 8/32 | inference | 198.35 | 198.81 | 1.009 [1.003, 1.038] | True |
| A/A | 8/32 | forward | 216.30 | 215.70 | 0.997 [0.993, 1.007] | True |
| A/A | 8/32 | backward | 304.34 | 302.84 | 1.016 [1.003, 1.028] | True |
| A/A | 8/32 | train | 528.98 | 528.16 | 1.011 [0.992, 1.020] | True |
| Recommended | 8/32 | inference | 194.71 | 125.64 | 1.544 [1.524, 1.565] | True |
| Recommended | 8/32 | forward | 212.28 | 136.38 | 1.568 [1.515, 1.587] | True |
| Recommended | 8/32 | backward | 300.91 | 175.09 | 1.721 [1.679, 1.733] | True |
| Recommended | 8/32 | train | 514.61 | 316.18 | 1.633 [1.626, 1.664] | True |
| A/A | 16/64 | inference | 194.99 | 194.11 | 1.002 [0.993, 1.009] | True |
| A/A | 16/64 | forward | 215.23 | 215.10 | 1.001 [0.991, 1.003] | True |
| A/A | 16/64 | backward | 294.68 | 295.33 | 0.997 [0.991, 1.004] | True |
| A/A | 16/64 | train | 516.86 | 512.33 | 1.010 [0.996, 1.025] | True |
| Recommended | 16/64 | inference | 201.08 | 129.21 | 1.553 [1.530, 1.597] | True |
| Recommended | 16/64 | forward | 216.36 | 142.07 | 1.522 [1.508, 1.562] | True |
| Recommended | 16/64 | backward | 301.27 | 175.06 | 1.727 [1.680, 1.780] | True |
| Recommended | 16/64 | train | 523.35 | 322.31 | 1.629 [1.616, 1.636] | True |
| A/A | 32/128 | inference | 200.72 | 200.98 | 1.000 [0.987, 1.014] | True |
| A/A | 32/128 | forward | 220.98 | 223.19 | 1.004 [0.989, 1.007] | True |
| A/A | 32/128 | backward | 303.80 | 304.21 | 1.004 [0.981, 1.022] | True |
| A/A | 32/128 | train | 527.55 | 528.80 | 0.990 [0.973, 1.010] | True |
| Recommended | 32/128 | inference | 196.38 | 131.21 | 1.500 [1.492, 1.521] | True |
| Recommended | 32/128 | forward | 222.64 | 146.63 | 1.518 [1.474, 1.536] | True |
| Recommended | 32/128 | backward | 300.66 | 176.87 | 1.711 [1.684, 1.744] | True |
| Recommended | 32/128 | train | 513.90 | 318.42 | 1.626 [1.588, 1.640] | True |

## Experimental combined kernels and graph replay

These profiles pass the full-model mean-loss gate but fail some composed random-adjoint cases. They are excluded from the recommended profile.

| MV/scalars | Phase | Reference ms | Candidate ms | Paired speedup × [95% CI] | Tolerance passed |
| --- | --- | --- | --- | --- | --- |
| 8/32 | inference | 205.67 | 125.69 | 1.633 [1.622, 1.644] | True |
| 8/32 | forward | 229.60 | 137.29 | 1.667 [1.662, 1.677] | True |
| 8/32 | backward | 339.42 | 165.95 | 2.061 [2.037, 2.075] | True |
| 8/32 | train | 565.80 | 303.75 | 1.861 [1.849, 1.891] | True |
| 16/64 | inference | 208.29 | 130.27 | 1.605 [1.599, 1.612] | True |
| 16/64 | forward | 233.06 | 142.93 | 1.628 [1.620, 1.640] | True |
| 16/64 | backward | 344.90 | 168.01 | 2.052 [2.037, 2.076] | True |
| 16/64 | train | 576.49 | 312.44 | 1.851 [1.836, 1.863] | True |
| 32/128 | inference | 206.74 | 130.43 | 1.589 [1.572, 1.603] | True |
| 32/128 | forward | 229.71 | 143.97 | 1.598 [1.589, 1.612] | True |
| 32/128 | backward | 382.27 | 190.22 | 2.015 [1.996, 2.078] | True |
| 32/128 | train | 632.64 | 341.65 | 1.843 [1.837, 1.874] | True |

## tolerance-norm-screen

| Variant | MV/scalars | Phase | Reference ms | Candidate ms | Paired speedup × [95% CI] | Tolerance passed |
| --- | --- | --- | --- | --- | --- | --- |
| norm_fused | 8/32 | train | 546.76 | 546.85 | 1.038 [0.973, 1.089] | True |
| norm_divide | 8/32 | train | 592.75 | 603.75 | 1.024 [1.008, 1.089] | True |
| norm_clamp | 8/32 | train | 642.20 | 626.23 | 1.020 [0.977, 1.063] | True |
| norm_bmm | 8/32 | train | 599.14 | 605.92 | 0.970 [0.943, 0.998] | True |
| norm_fused | 16/64 | train | 639.99 | 585.54 | 1.069 [1.033, 1.115] | True |
| norm_divide | 16/64 | train | 601.41 | 619.01 | 0.991 [0.923, 1.022] | True |
| norm_clamp | 16/64 | train | 611.42 | 625.06 | 0.966 [0.899, 1.075] | True |
| norm_bmm | 16/64 | train | 645.96 | 648.87 | 0.981 [0.959, 1.105] | True |
| norm_fused | 32/128 | train | 642.66 | 618.12 | 1.057 [1.021, 1.070] | True |
| norm_divide | 32/128 | train | 634.43 | 635.53 | 0.996 [0.967, 1.008] | True |
| norm_clamp | 32/128 | train | 584.20 | 600.56 | 0.998 [0.960, 1.053] | True |
| norm_bmm | 32/128 | train | 640.89 | 616.07 | 1.008 [0.982, 1.083] | True |

## tolerance-production-kernels

| Variant | MV/scalars | Phase | Reference ms | Candidate ms | Paired speedup × [95% CI] | Tolerance passed |
| --- | --- | --- | --- | --- | --- | --- |
| norm_release+scalar_release | 8/32 | train | 551.79 | 513.87 | 1.085 [1.064, 1.109] | True |
| norm_release+scalar_release+flash_aos | 8/32 | train | 562.61 | 506.92 | 1.110 [1.099, 1.124] | True |
| norm_release+scalar_release+flash_aos+views | 8/32 | train | 562.74 | 497.17 | 1.137 [1.119, 1.145] | True |
| norm_release+scalar_release | 16/64 | train | 561.87 | 507.62 | 1.113 [1.092, 1.120] | True |
| norm_release+scalar_release+flash_aos | 16/64 | train | 574.62 | 512.53 | 1.115 [1.110, 1.142] | True |
| norm_release+scalar_release+flash_aos+views | 16/64 | train | 837.51 | 726.98 | 1.146 [1.116, 1.154] | True |
| norm_release+scalar_release | 32/128 | train | 577.54 | 522.55 | 1.102 [1.075, 1.119] | True |
| norm_release+scalar_release+flash_aos | 32/128 | train | 581.57 | 519.24 | 1.119 [1.090, 1.134] | True |
| norm_release+scalar_release+flash_aos+views | 32/128 | train | 569.60 | 507.09 | 1.117 [1.106, 1.148] | True |

## tolerance-manual-graphs

| Variant | MV/scalars | Phase | Reference ms | Candidate ms | Paired speedup × [95% CI] | Tolerance passed |
| --- | --- | --- | --- | --- | --- | --- |
| views+manual_graphs | 8/32 | train | 680.39 | 419.65 | 1.567 [1.353, 1.607] | True |
| norm_release+views+manual_graphs | 8/32 | train | 521.60 | 356.52 | 1.580 [1.514, 1.633] | True |
| norm_release+scalar_release+flash_aos+views+manual_graphs | 8/32 | train | 508.92 | 290.49 | 1.766 [1.742, 1.806] | True |
| views+manual_graphs | 16/64 | train | 506.05 | 336.49 | 1.482 [1.458, 1.545] | True |
| norm_release+views+manual_graphs | 16/64 | train | 499.95 | 304.44 | 1.648 [1.614, 1.669] | True |
| norm_release+scalar_release+flash_aos+views+manual_graphs | 16/64 | train | 503.37 | 290.31 | 1.736 [1.694, 1.810] | True |
| views+manual_graphs | 32/128 | train | 522.55 | 352.04 | 1.468 [1.421, 1.523] | True |
| norm_release+views+manual_graphs | 32/128 | train | 537.30 | 326.20 | 1.641 [1.600, 1.667] | True |
| norm_release+scalar_release+flash_aos+views+manual_graphs | 32/128 | train | 597.97 | 350.72 | 1.780 [1.696, 1.899] | True |

## All screened combined forward/backward experiments

| Series | Variant | MV/scalars | Phase | Reference ms | Candidate ms | Paired speedup × [95% CI] | Tolerance passed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| tolerance-additional-screen | scalar_joint | 8/32 | train | 524.31 | 509.99 | 1.028 [1.004, 1.040] | True |
| tolerance-additional-screen | routing | 8/32 | train | 530.73 | 518.03 | 1.027 [0.891, 1.142] | True |
| tolerance-additional-screen | distance | 8/32 | train | 518.53 | 533.75 | 1.010 [0.798, 1.042] | True |
| tolerance-additional-screen | sdpa | 8/32 | train | 515.32 | 512.90 | 1.007 [0.973, 1.033] | True |
| tolerance-additional-screen | flash_release | 8/32 | train | 542.31 | 543.13 | 0.998 [0.752, 1.121] | True |
| tolerance-additional-screen | norm_release | 8/32 | train | 514.96 | 482.00 | 1.067 [1.047, 1.119] | True |
| tolerance-additional-screen | kingdon | 8/32 | train | 535.07 | 821.93 | 0.663 [0.604, 0.822] | True |
| tolerance-additional-screen | scalar_joint | 16/64 | train | 527.10 | 512.28 | 1.037 [0.970, 1.050] | True |
| tolerance-additional-screen | routing | 16/64 | train | 529.44 | 534.30 | 1.004 [0.976, 1.105] | True |
| tolerance-additional-screen | distance | 16/64 | train | 522.24 | 516.83 | 0.997 [0.979, 1.020] | True |
| tolerance-additional-screen | sdpa | 16/64 | train | 533.33 | 567.09 | 0.974 [0.707, 1.001] | True |
| tolerance-additional-screen | flash_release | 16/64 | train | 534.88 | 531.01 | 1.021 [0.917, 1.111] | True |
| tolerance-additional-screen | norm_release | 16/64 | train | 527.94 | 525.02 | 1.009 [0.949, 1.065] | True |
| tolerance-additional-screen | kingdon | 16/64 | train | 527.82 | 748.51 | 0.705 [0.691, 0.775] | True |
| tolerance-additional-screen | scalar_joint | 32/128 | train | 530.82 | 514.19 | 1.032 [1.021, 1.066] | True |
| tolerance-additional-screen | routing | 32/128 | train | 520.97 | 516.60 | 1.009 [0.992, 1.083] | True |
| tolerance-additional-screen | distance | 32/128 | train | 545.37 | 542.48 | 0.972 [0.881, 1.125] | True |
| tolerance-additional-screen | sdpa | 32/128 | train | 549.52 | 551.28 | 0.946 [0.908, 1.015] | True |
| tolerance-additional-screen | flash_release | 32/128 | train | 578.81 | 540.40 | 1.019 [0.891, 1.102] | True |
| tolerance-additional-screen | norm_release | 32/128 | train | 522.47 | 501.77 | 1.050 [1.009, 1.309] | True |
| tolerance-additional-screen | kingdon | 32/128 | train | 535.30 | 762.16 | 0.697 [0.670, 0.755] | True |
| tolerance-combined-screen | norm_release+scalar_joint | 8/32 | train | 527.25 | 477.92 | 1.103 [1.080, 1.122] | True |
| tolerance-combined-screen | norm_release+flash_aos | 8/32 | train | 519.99 | 488.96 | 1.060 [1.031, 1.101] | True |
| tolerance-combined-screen | norm_release+scalar_joint+flash_aos | 8/32 | train | 494.76 | 457.59 | 1.101 [1.071, 1.125] | True |
| tolerance-compile-screen | compile_norm | 8/32 | train | 522.70 | 533.86 | 0.992 [0.968, 1.015] | True |
| tolerance-compile-screen | compile_mlp | 8/32 | train | 526.82 | 611.62 | 0.886 [0.861, 0.891] | True |
| tolerance-compile-screen | compact+compile_mlp | 8/32 | train | 541.01 | 631.11 | 0.850 [0.821, 0.859] | True |
| tolerance-compile-screen | compile_norm | 16/64 | train | 539.53 | 535.75 | 1.032 [1.005, 1.052] | True |
| tolerance-compile-screen | compile_mlp | 16/64 | train | 531.16 | 658.91 | 0.808 [0.725, 0.884] | True |
| tolerance-compile-screen | compact+compile_mlp | 16/64 | train | 539.35 | 589.20 | 0.915 [0.909, 0.932] | True |
| tolerance-compile-screen | compile_norm | 32/128 | train | 568.96 | 547.66 | 1.067 [0.980, 1.075] | True |
| tolerance-compile-screen | compile_mlp | 32/128 | train | 539.46 | 564.20 | 0.957 [0.949, 0.965] | True |
| tolerance-compile-screen | compact+compile_mlp | 32/128 | train | 557.74 | 596.47 | 0.924 [0.859, 0.937] | True |
| tolerance-compile-uncached-screen | compile_mlp_uncached | 8/32 | train | 537.09 | 600.00 | 0.961 [0.879, 1.229] | True |
| tolerance-compile-uncached-screen | compile_mlp_uncached | 16/64 | train | 519.54 | 562.46 | 0.923 [0.901, 0.943] | True |
| tolerance-compile-uncached-screen | compile_mlp_uncached | 32/128 | train | 517.77 | 545.50 | 0.958 [0.930, 0.971] | True |
| tolerance-graphs-screen | compile_mlp_graphs | 8/32 | train | 591.70 | 626.51 | 0.940 [0.917, 0.956] | True |
| tolerance-linear-screen | compact | 8/32 | train | 527.55 | 542.21 | 0.971 [0.947, 1.179] | True |
| tolerance-linear-screen | structured | 8/32 | train | 583.33 | 1512.54 | 0.394 [0.375, 0.442] | True |
| tolerance-linear-screen | scalar | 8/32 | train | 697.01 | 701.45 | 1.021 [0.938, 1.038] | False |
| tolerance-linear-screen | adjoint | 8/32 | train | 699.20 | 714.84 | 0.978 [0.961, 1.041] | True |
| tolerance-linear-screen | pack | 8/32 | train | 626.43 | 586.20 | 1.003 [0.994, 1.128] | True |
| tolerance-linear-screen | grouped | 8/32 | train | 577.06 | 550.63 | 1.054 [0.857, 1.080] | True |
| tolerance-linear-screen | compact | 16/64 | train | 596.09 | 608.92 | 0.955 [0.886, 1.184] | True |
| tolerance-linear-screen | structured | 16/64 | train | 585.29 | 1566.47 | 0.374 [0.356, 0.397] | True |
| tolerance-linear-screen | scalar | 16/64 | train | 586.68 | 575.77 | 1.015 [0.920, 1.179] | False |
| tolerance-linear-screen | adjoint | 16/64 | train | 595.27 | 584.68 | 1.010 [0.885, 1.133] | True |
| tolerance-linear-screen | pack | 16/64 | train | 586.21 | 575.11 | 1.029 [0.993, 1.364] | True |
| tolerance-linear-screen | grouped | 16/64 | train | 612.05 | 580.43 | 1.050 [0.972, 1.198] | True |
| tolerance-linear-screen | compact | 32/128 | train | 602.51 | 604.81 | 0.998 [0.808, 1.142] | True |
| tolerance-linear-screen | structured | 32/128 | train | 630.42 | 1616.83 | 0.390 [0.366, 0.404] | True |
| tolerance-linear-screen | scalar | 32/128 | train | 919.88 | 901.01 | 1.019 [0.967, 1.039] | False |
| tolerance-linear-screen | adjoint | 32/128 | train | 616.68 | 614.42 | 1.013 [0.908, 1.050] | True |
| tolerance-linear-screen | pack | 32/128 | train | 595.01 | 569.52 | 1.028 [0.997, 1.135] | True |
| tolerance-linear-screen | grouped | 32/128 | train | 590.60 | 561.15 | 1.049 [0.804, 1.074] | True |
| tolerance-norm-screen | norm_fused | 8/32 | train | 546.76 | 546.85 | 1.038 [0.973, 1.089] | True |
| tolerance-norm-screen | norm_divide | 8/32 | train | 592.75 | 603.75 | 1.024 [1.008, 1.089] | True |
| tolerance-norm-screen | norm_clamp | 8/32 | train | 642.20 | 626.23 | 1.020 [0.977, 1.063] | True |
| tolerance-norm-screen | norm_bmm | 8/32 | train | 599.14 | 605.92 | 0.970 [0.943, 0.998] | True |
| tolerance-norm-screen | norm_fused | 16/64 | train | 639.99 | 585.54 | 1.069 [1.033, 1.115] | True |
| tolerance-norm-screen | norm_divide | 16/64 | train | 601.41 | 619.01 | 0.991 [0.923, 1.022] | True |
| tolerance-norm-screen | norm_clamp | 16/64 | train | 611.42 | 625.06 | 0.966 [0.899, 1.075] | True |
| tolerance-norm-screen | norm_bmm | 16/64 | train | 645.96 | 648.87 | 0.981 [0.959, 1.105] | True |
| tolerance-norm-screen | norm_fused | 32/128 | train | 642.66 | 618.12 | 1.057 [1.021, 1.070] | True |
| tolerance-norm-screen | norm_divide | 32/128 | train | 634.43 | 635.53 | 0.996 [0.967, 1.008] | True |
| tolerance-norm-screen | norm_clamp | 32/128 | train | 584.20 | 600.56 | 0.998 [0.960, 1.053] | True |
| tolerance-norm-screen | norm_bmm | 32/128 | train | 640.89 | 616.07 | 1.008 [0.982, 1.083] | True |
| tolerance-products-screen | flash | 8/32 | train | 543.76 | 573.37 | 0.962 [0.919, 0.967] | True |
| tolerance-products-screen | sparse_gp | 8/32 | train | 603.85 | 630.38 | 0.966 [0.897, 0.994] | True |
| tolerance-products-screen | sparse_all | 8/32 | train | 553.71 | 542.18 | 1.020 [0.995, 1.070] | True |
| tolerance-products-screen | flash | 16/64 | train | 526.31 | 557.61 | 0.938 [0.934, 0.944] | True |
| tolerance-products-screen | sparse_gp | 16/64 | train | 529.99 | 528.28 | 0.991 [0.977, 1.019] | True |
| tolerance-products-screen | sparse_all | 16/64 | train | 519.48 | 528.34 | 1.001 [0.943, 1.101] | True |
| tolerance-products-screen | flash | 32/128 | train | 529.05 | 563.38 | 0.936 [0.928, 0.976] | True |
| tolerance-products-screen | sparse_gp | 32/128 | train | 523.82 | 530.11 | 0.986 [0.968, 1.012] | True |
| tolerance-products-screen | sparse_all | 32/128 | train | 526.87 | 523.02 | 1.017 [1.006, 1.041] | True |

## Failed experiments

| Series | Width | Variant | Error |
| --- | --- | --- | --- |
| tolerance-additional-screen | 8 | kingdon_compile | InternalTorchDynamoError('NotImplementedError: UserDefinedObjectVariable(fromname) is not a constant\n\nfrom user code:\n   File "/home/rygielpt/VASCUL-AID/docs/gatr_runtime/study/tolerance_candidates.py", line 75, in op |
| tolerance-additional-screen | 16 | kingdon_compile | InternalTorchDynamoError('NotImplementedError: UserDefinedObjectVariable(fromname) is not a constant\n\nfrom user code:\n   File "/home/rygielpt/VASCUL-AID/docs/gatr_runtime/study/tolerance_candidates.py", line 75, in op |
| tolerance-additional-screen | 32 | kingdon_compile | InternalTorchDynamoError('NotImplementedError: UserDefinedObjectVariable(fromname) is not a constant\n\nfrom user code:\n   File "/home/rygielpt/VASCUL-AID/docs/gatr_runtime/study/tolerance_candidates.py", line 75, in op |
| tolerance-combined-screen | 8 | manual_graphs | RuntimeError('CUDA error: operation failed due to a previous error during capture\nCUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect.\nFor debugging co |
| tolerance-graphs-screen | 8 | compile_norm_graphs | RuntimeError('Error: accessing tensor output of CUDAGraphs that has been overwritten by a subsequent run. Stack trace: File "/home/rygielpt/VASCUL-AID/geometric-algebra-transformer/gatr/utils/misc.py", line 238, in decor |
| tolerance-last-directions | 16 | linear_compile | CacheLimitExceeded('cache_size_limit reached') |
| tolerance-last-directions | 32 | linear_compile | CacheLimitExceeded('cache_size_limit reached') |

## Complete-model memory

Graph caches are resident allocations, excluded from the incremental transient peaks. The reference timing shares the process and graph pools. Do not subtract the transient peaks to claim total-memory savings.

| MV/scalars | Phase | Reference transient peak MiB | Candidate transient peak MiB | Reference tape MiB | Candidate tape MiB | Candidate resident above warm fixture MiB | Candidate process reserved MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8/32 | inference | 20.60 | 14.83 | 0.00 | 0.00 | 317.77 | 1752.00 |
| 8/32 | forward | 416.94 | 215.67 | 0.00 | 0.00 | 317.77 | 2110.00 |
| 8/32 | backward | 6.47 | 5.36 | 414.42 | 213.09 | 530.86 | 2130.00 |
| 8/32 | train | 420.99 | 218.55 | 0.00 | 0.00 | 317.77 | 2130.00 |
| 16/64 | inference | 42.51 | 30.18 | 0.00 | 0.00 | 531.63 | 4678.00 |
| 16/64 | forward | 862.28 | 444.61 | 0.00 | 0.00 | 531.63 | 5300.00 |
| 16/64 | backward | 11.96 | 9.66 | 858.83 | 442.25 | 973.88 | 5376.00 |
| 16/64 | train | 870.89 | 452.01 | 0.00 | 0.00 | 531.63 | 5376.00 |
| 32/128 | inference | 81.27 | 56.86 | 0.00 | 0.00 | 1164.45 | 7406.00 |
| 32/128 | forward | 1879.14 | 947.07 | 0.00 | 0.00 | 1164.45 | 9012.00 |
| 32/128 | backward | 19.39 | 18.93 | 1859.45 | 936.89 | 2101.34 | 9080.00 |
| 32/128 | train | 1878.95 | 955.92 | 0.00 | 0.00 | 1164.45 | 9080.00 |

## AB-UPT reference

Reference ms is optimized AB-GATr; candidate ms is AB-UPT. A ratio above 1 means AB-UPT is faster. These architectures have different functions and parameter counts.

| UPT configuration | MV/scalars | Phase | Reference ms | Candidate ms | Paired speedup × [95% CI] | Tolerance passed |
| --- | --- | --- | --- | --- | --- | --- |
| config | 8/32 | inference | 125.57 | 20.10 | 6.302 [6.207, 6.339] |  |
| config | 8/32 | forward | 140.54 | 22.37 | 6.356 [6.234, 6.419] |  |
| config | 8/32 | backward | 178.88 | 32.93 | 5.467 [5.286, 5.605] |  |
| config | 8/32 | train | 332.25 | 59.34 | 5.646 [5.522, 5.815] |  |
| features | 8/32 | inference | 131.16 | 20.79 | 6.322 [6.247, 6.402] |  |
| features | 8/32 | forward | 142.67 | 22.64 | 6.302 [6.164, 6.406] |  |
| features | 8/32 | backward | 179.62 | 32.67 | 5.510 [5.422, 5.542] |  |
| features | 8/32 | train | 331.74 | 56.95 | 5.870 [5.770, 5.989] |  |
| config | 16/64 | inference | 130.71 | 20.60 | 6.348 [6.315, 6.486] |  |
| config | 16/64 | forward | 143.96 | 22.22 | 6.469 [6.353, 6.688] |  |
| config | 16/64 | backward | 181.26 | 33.50 | 5.469 [5.258, 5.534] |  |
| config | 16/64 | train | 333.85 | 58.54 | 5.775 [5.641, 5.919] |  |
| features | 16/64 | inference | 129.39 | 20.57 | 6.283 [6.250, 6.398] |  |
| features | 16/64 | forward | 145.11 | 22.55 | 6.457 [6.343, 6.530] |  |
| features | 16/64 | backward | 181.21 | 33.41 | 5.403 [5.218, 5.430] |  |
| features | 16/64 | train | 331.37 | 58.01 | 5.701 [5.646, 5.730] |  |
| config | 32/128 | inference | 131.67 | 19.84 | 6.664 [6.586, 6.705] |  |
| config | 32/128 | forward | 144.49 | 21.42 | 6.800 [6.568, 6.896] |  |
| config | 32/128 | backward | 181.55 | 32.69 | 5.486 [5.372, 5.562] |  |
| config | 32/128 | train | 365.52 | 64.07 | 5.729 [5.552, 5.847] |  |
| features | 32/128 | inference | 163.45 | 27.23 | 5.977 [5.761, 6.055] |  |
| features | 32/128 | forward | 174.52 | 29.75 | 6.028 [5.836, 6.205] |  |
| features | 32/128 | backward | 182.65 | 57.42 | 3.178 [3.141, 3.238] |  |
| features | 32/128 | train | 367.54 | 88.19 | 4.161 [4.018, 4.273] |  |

## Isolated component timings

| Component | MV/scalars | Phase | Reference ms | Candidate ms | Paired speedup × [95% CI] | Tolerance passed |
| --- | --- | --- | --- | --- | --- | --- |
| gp | 8/32 | inference | 0.23 | 0.14 | 1.670 [1.625, 1.769] | True |
| gp | 8/32 | forward | 0.24 | 0.14 | 1.733 [1.701, 1.853] | True |
| gp | 8/32 | backward | 0.47 | 0.23 | 2.064 [2.021, 2.100] | True |
| norm | 8/32 | inference | 0.33 | 0.15 | 2.128 [2.042, 2.205] | True |
| norm | 8/32 | forward | 0.37 | 0.15 | 2.487 [2.407, 2.633] | True |
| norm | 8/32 | backward | 0.88 | 0.17 | 5.294 [5.213, 5.320] | True |
| linear | 8/32 | inference | 0.86 | 0.89 | 0.973 [0.966, 0.977] | True |
| linear | 8/32 | forward | 0.91 | 0.91 | 1.003 [0.997, 1.009] | True |
| linear | 8/32 | backward | 2.31 | 2.26 | 1.035 [1.026, 1.048] | True |
| mlp | 8/32 | inference | 4.41 | 0.66 | 6.638 [6.593, 6.698] | True |
| mlp | 8/32 | forward | 4.69 | 0.69 | 6.786 [6.732, 6.861] | True |
| mlp | 8/32 | backward | 7.28 | 0.99 | 7.337 [7.264, 7.430] | True |
| mlp_experimental | 8/32 | inference | 4.41 | 0.65 | 6.771 [6.733, 6.808] | False |
| mlp_experimental | 8/32 | forward | 4.62 | 0.68 | 6.753 [6.739, 6.814] | False |
| mlp_experimental | 8/32 | backward | 7.35 | 0.89 | 8.283 [8.170, 8.337] | False |
| gp | 16/64 | inference | 0.26 | 0.15 | 1.862 [1.799, 1.916] | True |
| gp | 16/64 | forward | 0.28 | 0.15 | 1.849 [1.812, 1.947] | True |
| gp | 16/64 | backward | 0.65 | 0.25 | 2.597 [2.573, 2.630] | True |
| norm | 16/64 | inference | 0.33 | 0.16 | 2.091 [2.048, 2.182] | True |
| norm | 16/64 | forward | 0.38 | 0.15 | 2.462 [2.377, 2.687] | True |
| norm | 16/64 | backward | 0.92 | 0.18 | 5.213 [5.142, 5.322] | True |
| linear | 16/64 | inference | 0.86 | 0.88 | 0.974 [0.967, 0.977] | True |
| linear | 16/64 | forward | 0.91 | 0.92 | 1.000 [0.995, 1.004] | True |
| linear | 16/64 | backward | 1.61 | 1.55 | 1.042 [1.034, 1.048] | True |
| mlp | 16/64 | inference | 4.41 | 0.79 | 5.592 [5.563, 5.653] | True |
| mlp | 16/64 | forward | 5.79 | 0.93 | 6.070 [6.057, 6.174] | True |
| mlp | 16/64 | backward | 7.53 | 1.37 | 5.572 [5.499, 5.665] | True |
| mlp_experimental | 16/64 | inference | 4.35 | 0.76 | 5.730 [5.653, 5.770] | False |
| mlp_experimental | 16/64 | forward | 4.51 | 0.80 | 5.626 [5.577, 5.672] | False |
| mlp_experimental | 16/64 | backward | 7.38 | 1.17 | 6.328 [6.257, 6.410] | False |
| gp | 32/128 | inference | 0.30 | 0.14 | 2.095 [2.067, 2.169] | True |
| gp | 32/128 | forward | 0.31 | 0.14 | 2.147 [2.103, 2.233] | True |
| gp | 32/128 | backward | 1.02 | 0.24 | 4.265 [4.167, 4.294] | True |
| norm | 32/128 | inference | 0.32 | 0.15 | 2.076 [2.033, 2.193] | True |
| norm | 32/128 | forward | 0.37 | 0.15 | 2.438 [2.413, 2.497] | True |
| norm | 32/128 | backward | 1.08 | 0.18 | 6.161 [6.053, 6.267] | True |
| linear | 32/128 | inference | 0.88 | 0.91 | 0.974 [0.969, 0.982] | True |
| linear | 32/128 | forward | 0.92 | 0.92 | 1.000 [0.993, 1.007] | True |
| linear | 32/128 | backward | 1.58 | 1.53 | 1.041 [1.023, 1.047] | True |
| mlp | 32/128 | inference | 4.35 | 1.14 | 3.813 [3.777, 3.836] | True |
| mlp | 32/128 | forward | 4.76 | 1.18 | 4.025 [3.998, 4.037] | True |
| mlp | 32/128 | backward | 7.35 | 2.18 | 3.336 [3.276, 3.368] | True |
| mlp_experimental | 32/128 | inference | 4.46 | 1.09 | 4.081 [4.040, 4.109] | False |
| mlp_experimental | 32/128 | forward | 4.70 | 1.12 | 4.199 [4.169, 4.229] | False |
| mlp_experimental | 32/128 | backward | 7.54 | 1.82 | 4.115 [4.087, 4.154] | False |

## Isolated component memory

Incremental peak allocations exclude inputs and parameters. Backward tape is constructed before the backward timer and peak reset.

| Component | MV/scalars | Phase | Reference peak MiB | Candidate peak MiB | Reference tape MiB | Candidate tape MiB |
| --- | --- | --- | --- | --- | --- | --- |
| gp | 8/32 | inference | 8.500 | 0.500 | 0.000 | 0.000 |
| gp | 8/32 | forward | 8.500 | 0.500 | 0.000 | 0.000 |
| gp | 8/32 | backward | 24.500 | 1.500 | 0.500 | 0.500 |
| norm | 8/32 | inference | 0.508 | 0.508 | 0.000 | 0.000 |
| norm | 8/32 | forward | 1.512 | 0.508 | 0.000 | 0.000 |
| norm | 8/32 | backward | 2.000 | 0.500 | 1.508 | 0.508 |
| linear | 8/32 | inference | 1.656 | 1.656 | 0.000 | 0.000 |
| linear | 8/32 | forward | 2.250 | 2.375 | 0.000 | 0.000 |
| linear | 8/32 | backward | 1.224 | 1.095 | 1.188 | 1.188 |
| mlp | 8/32 | inference | 5.000 | 0.625 | 0.000 | 0.000 |
| mlp | 8/32 | forward | 8.001 | 0.625 | 0.000 | 0.000 |
| mlp | 8/32 | backward | 9.706 | 0.000 | 6.291 | 0.625 |
| mlp_experimental | 8/32 | inference | 5.000 | 0.625 | 0.000 | 0.000 |
| mlp_experimental | 8/32 | forward | 8.001 | 0.625 | 0.000 | 0.000 |
| mlp_experimental | 8/32 | backward | 9.706 | 0.000 | 6.291 | 0.625 |
| gp | 16/64 | inference | 17.000 | 1.000 | 0.000 | 0.000 |
| gp | 16/64 | forward | 17.000 | 1.000 | 0.000 | 0.000 |
| gp | 16/64 | backward | 49.000 | 3.000 | 1.000 | 1.000 |
| norm | 16/64 | inference | 1.008 | 1.008 | 0.000 | 0.000 |
| norm | 16/64 | forward | 3.012 | 1.008 | 0.000 | 0.000 |
| norm | 16/64 | backward | 4.000 | 1.000 | 3.008 | 1.008 |
| linear | 16/64 | inference | 2.500 | 2.500 | 0.000 | 0.000 |
| linear | 16/64 | forward | 3.625 | 3.875 | 0.000 | 0.000 |
| linear | 16/64 | backward | 2.583 | 2.317 | 2.500 | 2.500 |
| mlp | 16/64 | inference | 10.000 | 1.250 | 0.000 | 0.000 |
| mlp | 16/64 | forward | 15.501 | 1.250 | 0.000 | 0.000 |
| mlp | 16/64 | backward | 19.191 | 0.000 | 14.376 | 1.250 |
| mlp_experimental | 16/64 | inference | 10.000 | 1.250 | 0.000 | 0.000 |
| mlp_experimental | 16/64 | forward | 15.501 | 1.250 | 0.000 | 0.000 |
| mlp_experimental | 16/64 | backward | 19.191 | 0.000 | 13.036 | 1.250 |
| gp | 32/128 | inference | 34.000 | 2.000 | 0.000 | 0.000 |
| gp | 32/128 | forward | 34.000 | 2.000 | 0.000 | 0.000 |
| gp | 32/128 | backward | 98.000 | 6.000 | 2.000 | 2.000 |
| norm | 32/128 | inference | 2.689 | 2.689 | 0.000 | 0.000 |
| norm | 32/128 | forward | 6.693 | 2.689 | 0.000 | 0.000 |
| norm | 32/128 | backward | 8.000 | 2.000 | 6.689 | 2.689 |
| linear | 32/128 | inference | 6.000 | 6.000 | 0.000 | 0.000 |
| linear | 32/128 | forward | 6.750 | 7.250 | 0.000 | 0.000 |
| linear | 32/128 | backward | 5.704 | 5.141 | 5.500 | 5.500 |
| mlp | 32/128 | inference | 20.000 | 2.500 | 0.000 | 0.000 |
| mlp | 32/128 | forward | 32.001 | 2.500 | 0.000 | 0.000 |
| mlp | 32/128 | backward | 37.509 | 0.000 | 27.890 | 2.500 |
| mlp_experimental | 32/128 | inference | 20.000 | 2.500 | 0.000 | 0.000 |
| mlp_experimental | 32/128 | forward | 32.863 | 2.500 | 0.000 | 0.000 |
| mlp_experimental | 32/128 | backward | 36.648 | 0.000 | 31.613 | 2.500 |

## Isolated forward arithmetic

Dispatcher counts cover recognized PyTorch operations. Zero means the profiler lacks visibility into custom Triton or captured work. Sparse GP logical FLOPs count 192 multiplications plus 176 additions per multivector, excluding checks and indexing.

| Component | MV/scalars | Reference dispatcher FLOPs | Candidate dispatcher FLOPs | Candidate arithmetic interpretation |
| --- | --- | --- | --- | --- |
| gp | 8/32 | 67239936 | 0 | 3014656 sparse logical FLOPs |
| norm | 8/32 | 262144 | 0 | Same logical operation; replay/fusion reduces overhead |
| linear | 8/32 | 37027840 | 37027840 | Same logical operation; replay/fusion reduces overhead |
| mlp | 8/32 | 210051073 | 0 | Same logical operation; replay/fusion reduces overhead |
| mlp_experimental | 8/32 | 210051073 | 0 | Same logical operation; replay/fusion reduces overhead |
| gp | 16/64 | 134479872 | 0 | 6029312 sparse logical FLOPs |
| norm | 16/64 | 524288 | 0 | Same logical operation; replay/fusion reduces overhead |
| linear | 16/64 | 148045824 | 148045824 | Same logical operation; replay/fusion reduces overhead |
| mlp | 16/64 | 705576961 | 0 | Same logical operation; replay/fusion reduces overhead |
| mlp_experimental | 16/64 | 705576961 | 0 | Same logical operation; replay/fusion reduces overhead |
| gp | 32/128 | 268959744 | 0 | 12058624 sparse logical FLOPs |
| norm | 32/128 | 1048576 | 0 | Same logical operation; replay/fusion reduces overhead |
| linear | 32/128 | 592052224 | 592052224 | Same logical operation; replay/fusion reduces overhead |
| mlp | 32/128 | 2553053185 | 0 | Same logical operation; replay/fusion reduces overhead |
| mlp_experimental | 32/128 | 2553053185 | 0 | Same logical operation; replay/fusion reduces overhead |

## Dispatcher FLOPs and CUDA event counts

Dispatcher FLOPs omit Triton and attention kernels. Graph replay hides captured ATen operators. Zero or reduced dispatcher counts for a graph are not arithmetic savings. The flash and graph profiles execute the same forward arithmetic for normal single-call use.

| MV/scalars | Variant | Phase | Dispatcher FLOPs | CUDA events | Copy calls |
| --- | --- | --- | --- | --- | --- |
| 8/32 | native | inference | 14124261525 | 4240 | 1100 |
| 8/32 | native | forward | 14124261525 | 4240 | 1096 |
| 8/32 | native | backward | 24000121714 | 9419 | 2153 |
| 8/32 | native | train | 38124383247 | 13683 | 3249 |
| 8/32 | prior | inference | 14118480021 | 3337 | 860 |
| 8/32 | prior | forward | 14123903125 | 3447 | 676 |
| 8/32 | prior | backward | 23999763104 | 7028 | 849 |
| 8/32 | prior | train | 38123666237 | 10499 | 1525 |
| 8/32 | norm | inference | 14113056917 | 3137 | 860 |
| 8/32 | norm | forward | 14113056917 | 3167 | 676 |
| 8/32 | norm | backward | 23978027680 | 5848 | 869 |
| 8/32 | norm | train | 38091084605 | 9039 | 1545 |
| 8/32 | scalar | inference | 14113056917 | 3137 | 860 |
| 8/32 | scalar | forward | 14113056917 | 3373 | 676 |
| 8/32 | scalar | backward | 23978027680 | 5723 | 869 |
| 8/32 | scalar | train | 38091084605 | 9120 | 1545 |
| 8/32 | flash | inference | 12743043221 | 3036 | 822 |
| 8/32 | flash | forward | 12743043221 | 3272 | 638 |
| 8/32 | flash | backward | 22560877201 | 5568 | 884 |
| 8/32 | flash | train | 35303920430 | 8864 | 1522 |
| 8/32 | graph | inference | 3970836501 | 3141 | 597 |
| 8/32 | graph | forward | 3970836501 | 3377 | 503 |
| 8/32 | graph | backward | 7336045201 | 5658 | 584 |
| 8/32 | graph | train | 11306881710 | 9059 | 1087 |
| 16/64 | native | inference | 47444433578 | 4279 | 1100 |
| 16/64 | native | forward | 47444433578 | 4279 | 1096 |
| 16/64 | native | backward | 86302931554 | 9544 | 2153 |
| 16/64 | native | train | 133747365140 | 13847 | 3249 |
| 16/64 | prior | inference | 47432870570 | 3376 | 860 |
| 16/64 | prior | forward | 47443716778 | 3486 | 676 |
| 16/64 | prior | backward | 86302214544 | 7157 | 849 |
| 16/64 | prior | train | 133745931330 | 10667 | 1525 |
| 16/64 | norm | inference | 47422024362 | 3176 | 860 |
| 16/64 | norm | forward | 47422024362 | 3206 | 676 |
| 16/64 | norm | backward | 86258786704 | 5977 | 869 |
| 16/64 | norm | train | 133680811074 | 9207 | 1545 |
| 16/64 | scalar | inference | 47422024362 | 3176 | 860 |
| 16/64 | scalar | forward | 47422024362 | 3416 | 676 |
| 16/64 | scalar | backward | 86258786704 | 5826 | 869 |
| 16/64 | scalar | train | 133680811074 | 9266 | 1545 |
| 16/64 | flash | inference | 44715616938 | 3075 | 822 |
| 16/64 | flash | forward | 44715616938 | 3315 | 638 |
| 16/64 | flash | backward | 83424485761 | 5671 | 884 |
| 16/64 | flash | train | 128140102707 | 9010 | 1522 |
| 16/64 | graph | inference | 14349103658 | 3180 | 597 |
| 16/64 | graph | forward | 14349103658 | 3420 | 503 |
| 16/64 | graph | backward | 27419058561 | 5761 | 584 |
| 16/64 | graph | train | 41768162227 | 9205 | 1087 |
| 32/128 | native | inference | 171773497045 | 4381 | 1100 |
| 32/128 | native | forward | 171773497045 | 4381 | 1096 |
| 32/128 | native | backward | 325816883266 | 9640 | 2153 |
| 32/128 | native | train | 497590380319 | 14045 | 3249 |
| 32/128 | prior | inference | 171750371029 | 3478 | 860 |
| 32/128 | prior | forward | 171772063445 | 3588 | 676 |
| 32/128 | prior | backward | 325815449456 | 7253 | 849 |
| 32/128 | prior | train | 497587512909 | 10865 | 1525 |
| 32/128 | norm | inference | 171728678613 | 3278 | 860 |
| 32/128 | norm | forward | 171728678613 | 3308 | 676 |
| 32/128 | norm | backward | 325728636784 | 6073 | 869 |
| 32/128 | norm | train | 497457315405 | 9405 | 1545 |
| 32/128 | scalar | inference | 171728678613 | 3278 | 860 |
| 32/128 | scalar | forward | 171728678613 | 3490 | 676 |
| 32/128 | scalar | backward | 325728636784 | 5912 | 869 |
| 32/128 | scalar | train | 497457315405 | 9426 | 1545 |
| 32/128 | flash | inference | 166349483733 | 3177 | 822 |
| 32/128 | flash | forward | 166349483733 | 3389 | 638 |
| 32/128 | flash | backward | 320060034913 | 5757 | 884 |
| 32/128 | flash | train | 486409518654 | 9170 | 1522 |
| 32/128 | graph | inference | 54328002133 | 3282 | 597 |
| 32/128 | graph | forward | 54328002133 | 3494 | 503 |
| 32/128 | graph | backward | 105826127713 | 5847 | 584 |
| 32/128 | graph | train | 160154129854 | 9365 | 1087 |
| 8/32 | accepted_graph | inference | 4122126357 | 3172 | 600 |
| 8/32 | accepted_graph | forward | 4122126357 | 3202 | 506 |
| 8/32 | accepted_graph | backward | 7460825745 | 5863 | 584 |
| 8/32 | accepted_graph | train | 11582952110 | 9089 | 1090 |
| 16/64 | accepted_graph | inference | 14618063402 | 3211 | 600 |
| 16/64 | accepted_graph | forward | 14618063402 | 3241 | 506 |
| 16/64 | accepted_graph | backward | 27668619649 | 5992 | 584 |
| 16/64 | accepted_graph | train | 42286683059 | 9257 | 1090 |
| 32/128 | accepted_graph | inference | 54832301653 | 3313 | 600 |
| 32/128 | accepted_graph | forward | 54832301653 | 3343 | 506 |
| 32/128 | accepted_graph | backward | 106325249889 | 6088 | 584 |
| 32/128 | accepted_graph | train | 161157551550 | 9455 | 1090 |
