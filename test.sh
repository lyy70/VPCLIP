
CUDA_VISIBLE_DEVICES=4 python test9.py \
--dataset dtd \
--data_path /mnt/data/Dataset/industry_anomaly_detection/DTD/ \
--save_path ./results/dtd_9_mlp_r_0.1 \
--checkpoint_path ./checkpoint/mvtec_9_mlp_r_0.1/epoch_15.pth