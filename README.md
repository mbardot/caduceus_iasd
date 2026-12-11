# caduceus_iasd

# pre training results


=== Pre-training: mamba ===
[mamba] total_params=468,736 | trainable_params=468,736
Device: cuda | AMP dtype: torch.bfloat16 | Scaler: False
Model: mamba | Trainable params: 468,736
[Step 5/70] lr=5.00e-04 | train_loss=1.9058 | train_acc=0.2095
[Step 10/70] lr=4.93e-04 | train_loss=1.6589 | train_acc=0.2810
  --> [Val @ Step 10] val_loss=1.5317 | val_acc=0.2973
[Step 15/70] lr=4.74e-04 | train_loss=1.4640 | train_acc=0.3087
[Step 20/70] lr=4.43e-04 | train_loss=1.3636 | train_acc=0.3333
  --> [Val @ Step 20] val_loss=1.3613 | val_acc=0.3273
[Step 25/70] lr=4.03e-04 | train_loss=1.3539 | train_acc=0.3233
[Step 30/70] lr=3.55e-04 | train_loss=1.3355 | train_acc=0.3435
  --> [Val @ Step 30] val_loss=1.3418 | val_acc=0.3299
[Step 35/70] lr=3.02e-04 | train_loss=1.3315 | train_acc=0.3455
[Step 40/70] lr=2.48e-04 | train_loss=1.3319 | train_acc=0.3423
  --> [Val @ Step 40] val_loss=1.3339 | val_acc=0.3466
[Step 45/70] lr=1.95e-04 | train_loss=1.3314 | train_acc=0.3384
[Step 50/70] lr=1.47e-04 | train_loss=1.3258 | train_acc=0.3497
  --> [Val @ Step 50] val_loss=1.3315 | val_acc=0.3436
[Step 55/70] lr=1.07e-04 | train_loss=1.3333 | train_acc=0.3447
[Step 60/70] lr=7.58e-05 | train_loss=1.3236 | train_acc=0.3436
  --> [Val @ Step 60] val_loss=1.3268 | val_acc=0.3459
[Step 65/70] lr=5.65e-05 | train_loss=1.3230 | train_acc=0.3504
[Step 70/70] lr=5.00e-05 | train_loss=1.3241 | train_acc=0.3585
  --> [Val @ Step 70] val_loss=1.3266 | val_acc=0.3455
Finished pre-training mamba at step 70. Best val_loss: 1.3266
Held-out Test (mamba) -> loss: 1.3250 | acc: 0.3507

=== Pre-training: bimamba ===
[bimamba] total_params=541,440 | trainable_params=541,440
Device: cuda | AMP dtype: torch.bfloat16 | Scaler: False
Model: bimamba | Trainable params: 541,440
[Step 5/70] lr=5.00e-04 | train_loss=1.6825 | train_acc=0.3094
[Step 10/70] lr=4.93e-04 | train_loss=1.4846 | train_acc=0.3533
  --> [Val @ Step 10] val_loss=1.3843 | val_acc=0.3694
[Step 15/70] lr=4.74e-04 | train_loss=1.3543 | train_acc=0.3918
[Step 20/70] lr=4.43e-04 | train_loss=1.3225 | train_acc=0.3841
  --> [Val @ Step 20] val_loss=1.2899 | val_acc=0.4009
[Step 25/70] lr=4.03e-04 | train_loss=1.2852 | train_acc=0.3889
[Step 30/70] lr=3.55e-04 | train_loss=1.2853 | train_acc=0.3969
  --> [Val @ Step 30] val_loss=1.2636 | val_acc=0.4054
[Step 35/70] lr=3.02e-04 | train_loss=1.2681 | train_acc=0.4100
[Step 40/70] lr=2.48e-04 | train_loss=1.2811 | train_acc=0.4021
  --> [Val @ Step 40] val_loss=1.2938 | val_acc=0.3893
[Step 45/70] lr=1.95e-04 | train_loss=1.2543 | train_acc=0.3926
[Step 50/70] lr=1.47e-04 | train_loss=1.2675 | train_acc=0.4108
  --> [Val @ Step 50] val_loss=1.2570 | val_acc=0.4122
[Step 55/70] lr=1.07e-04 | train_loss=1.2671 | train_acc=0.4002
[Step 60/70] lr=7.58e-05 | train_loss=1.2582 | train_acc=0.4013
  --> [Val @ Step 60] val_loss=1.2516 | val_acc=0.4100
[Step 65/70] lr=5.65e-05 | train_loss=1.2639 | train_acc=0.4097
[Step 70/70] lr=5.00e-05 | train_loss=1.2542 | train_acc=0.4043
  --> [Val @ Step 70] val_loss=1.2315 | val_acc=0.4327
Finished pre-training bimamba at step 70. Best val_loss: 1.2315
Held-out Test (bimamba) -> loss: 1.2517 | acc: 0.4117

=== Pre-training: mambadna ===
[mambadna] total_params=164,864 | trainable_params=164,864
Device: cuda | AMP dtype: torch.bfloat16 | Scaler: False
Model: mambadna | Trainable params: 164,864
[Step 5/70] lr=5.00e-04 | train_loss=2.0553 | train_acc=0.1803
[Step 10/70] lr=4.93e-04 | train_loss=1.8249 | train_acc=0.2194
  --> [Val @ Step 10] val_loss=1.6722 | val_acc=0.2673
[Step 15/70] lr=4.74e-04 | train_loss=1.5947 | train_acc=0.2834
[Step 20/70] lr=4.43e-04 | train_loss=1.4916 | train_acc=0.3224
  --> [Val @ Step 20] val_loss=1.4598 | val_acc=0.3243
[Step 25/70] lr=4.03e-04 | train_loss=1.4459 | train_acc=0.3353
[Step 30/70] lr=3.55e-04 | train_loss=1.3877 | train_acc=0.3714
  --> [Val @ Step 30] val_loss=1.3582 | val_acc=0.3924
[Step 35/70] lr=3.02e-04 | train_loss=1.3437 | train_acc=0.3945
[Step 40/70] lr=2.48e-04 | train_loss=1.3262 | train_acc=0.3979
  --> [Val @ Step 40] val_loss=1.3498 | val_acc=0.3887
[Step 45/70] lr=1.95e-04 | train_loss=1.3361 | train_acc=0.3660
[Step 50/70] lr=1.47e-04 | train_loss=1.3151 | train_acc=0.3951
  --> [Val @ Step 50] val_loss=1.3143 | val_acc=0.3770
[Step 55/70] lr=1.07e-04 | train_loss=1.3165 | train_acc=0.3980
[Step 60/70] lr=7.58e-05 | train_loss=1.3175 | train_acc=0.3942
  --> [Val @ Step 60] val_loss=1.3006 | val_acc=0.4027
[Step 65/70] lr=5.65e-05 | train_loss=1.2995 | train_acc=0.4029
[Step 70/70] lr=5.00e-05 | train_loss=1.2907 | train_acc=0.4090
  --> [Val @ Step 70] val_loss=1.2833 | val_acc=0.4314
Finished pre-training mambadna at step 70. Best val_loss: 1.2833
Held-out Test (mambadna) -> loss: 1.2939 | acc: 0.4041