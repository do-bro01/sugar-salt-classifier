| 실험 | 모델 | 방식 | 최적화 | 증강 | 학습 파라미터 | 검증 | 테스트(프레임) | 테스트(영상) | 학습 시간 |
|---|---|---|---|---|---|---|---|---|---|
| cnn_basic_scratch_adam_noaug | cnn_basic | scratch | adam | X | 197,026 | 100.0% | 50.8% | 50.0% | 157s |
| cnn_basic_scratch_sgd_noaug | cnn_basic | scratch | sgd | X | 197,026 | 81.7% | 48.4% | 50.0% | 156s |
| cnn_tuned_scratch_adam_aug | cnn_tuned | scratch | adam | O | 288,162 | 96.5% | 79.4% | 75.0% | 222s |
| cnn_tuned_scratch_adam_noaug | cnn_tuned | scratch | adam | X | 288,162 | 100.0% | 49.2% | 50.0% | 203s |
| mobilenet_v3_finetune_adam_aug | mobilenet_v3 | finetune | adam | O | 4,204,594 | 100.0% | 100.0% | 100.0% | 182s |
| resnet18_finetune_adam_aug | resnet18 | finetune | adam | O | 11,177,538 | 100.0% | 100.0% | 100.0% | 184s |
| resnet18_transfer_adam_aug | resnet18 | transfer | adam | O | 1,026 | 99.0% | 98.4% | 100.0% | 146s |
