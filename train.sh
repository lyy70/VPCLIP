CUDA_VISIBLE_DEVICES=5 python test10.py \
--dataset mvtec \
--data_path /mnt/data/Dataset/industry_anomaly_detection/mvtec/ \
--save_path ./results/mvtec_10_L1 \
--checkpoint_path ./checkpoint/visa_10_L1/epoch_15.pth