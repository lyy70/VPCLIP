from logger import get_logger
import time
import cv2
from skimage import measure
from sklearn.metrics import auc, roc_auc_score, average_precision_score, precision_recall_curve
import lib
import torch
import argparse
from utils import winSplit, calWinAnoMap
import torch.nn.functional as F
from prompt_ensemble import CLIP_PromptLearner
from dataset import Dataset
from metrics import image_level_metrics, pixel_level_metrics
import os
import random
import numpy as np
from tabulate import tabulate
from utils import get_transform, GlobalFeatureAdapter
from tqdm import tqdm
from scipy.ndimage import gaussian_filter

device = "cuda:0" if torch.cuda.is_available() else "cpu"

##############################################
def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
def cal_pro_score(masks, amaps, max_step=200, expect_fpr=0.3):
    binary_amaps = np.zeros_like(amaps, dtype=bool)
    min_th, max_th = amaps.min(), amaps.max()
    delta = (max_th - min_th) / max_step
    pros, fprs, ths = [], [], []
    for th in np.arange(min_th, max_th, delta):
        binary_amaps[amaps <= th], binary_amaps[amaps > th] = 0, 1
        pro = []
        for binary_amap, mask in zip(binary_amaps, masks):
            for region in measure.regionprops(measure.label(mask)):
                tp_pixels = binary_amap[region.coords[:, 0], region.coords[:, 1]].sum()
                pro.append(tp_pixels / region.area)
        inverse_masks = 1 - masks
        fp_pixels = np.logical_and(inverse_masks, binary_amaps).sum()
        fpr = fp_pixels / inverse_masks.sum()
        pros.append(np.array(pro).mean())
        fprs.append(fpr)
        ths.append(th)
    pros, fprs, ths = np.array(pros), np.array(fprs), np.array(ths)
    idxes = fprs < expect_fpr
    fprs = fprs[idxes]
    fprs = (fprs - fprs.min()) / (fprs.max() - fprs.min())
    pro_auc = auc(fprs, pros[idxes])
    return pro_auc
def apply_ad_scoremap(image, scoremap, alpha=0.6):
    np_image = np.asarray(image, dtype=float)
    scoremap = (scoremap * 255).astype(np.uint8)
    scoremap = cv2.applyColorMap(scoremap, cv2.COLORMAP_JET)
    scoremap = cv2.cvtColor(scoremap, cv2.COLOR_BGR2RGB)
    return (alpha * np_image + (1 - alpha) * scoremap).astype(np.uint8)
def normalize(pred, max_value=None, min_value=None):
    if max_value is None or min_value is None:
        return (pred - pred.min()) / (pred.max() - pred.min())
    else:
        return (pred - min_value) / (max_value - min_value)
##############################################
def test(args):
    ##############################################
    logger = get_logger(args.save_path, name='test', mode='w')
    logger.info("========== Testing Configuration ==========")
    for arg, value in vars(args).items():
        logger.info(f"{arg}: {value}")
    ###########################################################
    if hasattr(args, "seed"):
        setup_seed(args.seed)
        logger.info(f"Random seed set to {args.seed}")
    ##############################################
    img_size = args.image_size
    dataset_dir = args.data_path
    save_path = args.save_path
    dataset_name = args.dataset
    features_list = args.features_list
    patchsize = args.patchsize
    winsize = args.winsize
    stride = args.stride
    winSpliter = winSplit(imgsize=img_size, patchsize=patchsize, winsize=winsize, stride=stride)
    ##############################################
    CLIP_parameters = {"Prompt_length": args.n_ctx,
                       "learnabel_text_embedding_depth": args.depth,
                        "learnabel_text_embedding_length": args.t_n_ctx}
    model, _ = lib.load("ViT-L/14@336px", device=device, design_details=CLIP_parameters)
    model.eval()
    ####################################################
    preprocess, target_transform = get_transform(args)
    test_data = Dataset(root=args.data_path, transform=preprocess, target_transform=target_transform,
                        dataset_name=args.dataset)
    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=1, shuffle=False, num_workers=0)
    obj_list = test_data.obj_list
    ####################################################
    results = {}
    results['cls_names'] = []
    results['imgs_masks'] = []
    results['anomaly_maps'] = []
    results['gt_sp'] = []
    results['pr_sp'] = []
    ####################################################
    checkpoint = torch.load(args.checkpoint_path, map_location="cpu")
    prompt_learner = CLIP_PromptLearner(model.to("cpu"), CLIP_parameters)
    prompt_learner.load_state_dict(checkpoint["prompt_learner"])
    prompt_learner.to(device)
    model.to(device)
    model.visual.DAPM_replace(DPAM_layer=20)
    ###################################################
    prompt_learner.eval()
    model.eval()
    model.to(device)
    # total_time = 0
    # num_images = len(test_dataloader)
    # model_params = sum(p.numel() for p in model.parameters())
    # prompt_params = sum(p.numel() for p in prompt_learner.parameters())
    # total_params = model_params + prompt_params
    #
    # print(f"CLIP parameters: {model_params / 1e6:.2f}M")
    # print(f"PromptLearner parameters: {prompt_params / 1e6:.2f}M")
    # print(f"Total parameters: {total_params / 1e6:.8f}M")
    ####################################################
    for idx, items in enumerate(tqdm(test_dataloader)):
        start_time = time.time()
        image = items['img'].to(device)
        win_image = image.clone()
        with torch.no_grad():
            win_images, win_masklist = winSpliter(win_image)
            win_images = F.interpolate(win_images, size=img_size, mode='bilinear', align_corners=True)

        cls_name = items['cls_name']
        results['cls_names'].append(cls_name[0])
        gt_mask = items['img_mask']
        gt_mask[gt_mask > 0.5], gt_mask[gt_mask <= 0.5] = 1, 0
        results['imgs_masks'].append(gt_mask)
        results['gt_sp'].append(items['anomaly'].item())
        ####################################################
        with torch.no_grad():
            start_time = time.time()
            image_feature, patch_token = model.encode_image(image, features_list, DPAM_layer=20)
            image_feature = image_feature / image_feature.norm(dim=-1, keepdim=True)
            patch_token = patch_token / patch_token.norm(dim=-1, keepdim=True)
            ################################################
            win_image_features = []
            win_patch_tokens = []
            for win_img in win_images:
                win_image_feature, win_patch_token = model.encode_image(win_img.unsqueeze(0), features_list, DPAM_layer=20)
                win_image_feature = win_image_feature / win_image_feature.norm(dim=-1, keepdim=True)
                win_image_features.append(win_image_feature.squeeze(0))
                win_patch_tokens.append(win_patch_token.squeeze(0))
            #################################################
            prompts, tokenized_prompts, compound_prompts_text = prompt_learner(cls_id=None)
            text_features = model.encode_text_learn(prompts, tokenized_prompts, compound_prompts_text).float()
            text_features = torch.stack(torch.chunk(text_features, dim=0, chunks=2), dim=1)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            ####################图像级异常分数############################
            text_probs = image_feature @ text_features.permute(0, 2, 1)
            text_probs = (text_probs / 0.07).softmax(-1)
            text_probs = text_probs[:, 0, 1]
            #####################窗口图像的异常分数###########################
            # win_image_features = torch.stack(win_image_features).to(device)  # [9,768]
            # win_text_probs = win_image_features @ text_features.permute(0, 2, 1)
            # win_text_probs = (win_text_probs / 0.07).softmax(-1)
            # win_text_probs = (win_text_probs[:, :, 1].max()).unsqueeze(0)
            ######################像素级异常分数##########################
            anomaly_map = patch_token @ text_features.permute(0, 2, 1)
            anomaly_map = (anomaly_map / 0.07).softmax(-1)
            B, L, C = anomaly_map.shape
            H = int(np.sqrt(L))
            anomaly_map = F.interpolate(anomaly_map.permute(0, 2, 1).view(B, 2, H, H),
                                        size=img_size, mode='bilinear', align_corners=True)
            anomaly_map = (anomaly_map[:, 1, :, :] + (1 - anomaly_map[:, 0, :, :])) / 2
            anomaly_map = torch.from_numpy(gaussian_filter(anomaly_map.detach().cpu(), sigma=args.sigma)).to(device)
            ######################异常图可视化##########################
            path = items['img_path']
            cls = path[0].split('/')[-2]
            filename = path[0].split('/')[-1]
            a = cv2.imread(path[0])
            vis = cv2.cvtColor(cv2.resize(a, (img_size, img_size)), cv2.COLOR_BGR2RGB)  # RGB
            mask = normalize(anomaly_map[0].squeeze(0).detach().cpu().numpy())
            vis = apply_ad_scoremap(vis, mask)
            vis = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)  # BGR
            save_vis = os.path.join(save_path, 'imgs', cls_name[0], cls, f"anomaly_map")
            if not os.path.exists(save_vis):
                os.makedirs(save_vis)
            cv2.imwrite(os.path.join(save_vis, filename), vis)
            ######################窗口图像像素级异常分数##########################
            w_anomaly_map = []
            win_images_np = win_images.cpu().numpy()
            for i, w_patch_token in enumerate(win_patch_tokens):
                w_patch_token = w_patch_token / w_patch_token.norm(dim=-1, keepdim=True)
                wanomaly_map = w_patch_token @ text_features.permute(0, 2, 1)
                wanomaly_map = (wanomaly_map / 0.07).softmax(-1)
                w_anomaly_map.append(wanomaly_map.squeeze(0))
            w_anomaly_map = torch.stack(w_anomaly_map)#Tensor:[9,1369,2]
            w_anomaly_map = calWinAnoMap(w_anomaly_map, win_masklist, winsize, 37, device) #17,13  #[1,1,37,37]
            w_anomaly_map = F.interpolate(w_anomaly_map, size=img_size, mode='bilinear', align_corners=True)
            w_anomaly_map = torch.from_numpy(gaussian_filter(w_anomaly_map[0].detach().cpu(), sigma=args.sigma)).to(device)
            ############# visualization #############
            path = items['img_path']
            cls = path[0].split('/')[-2]
            filename = path[0].split('/')[-1]
            vis = cv2.cvtColor(cv2.resize(cv2.imread(path[0]), (img_size, img_size)), cv2.COLOR_BGR2RGB)  # RGB
            mask = normalize(w_anomaly_map[0].squeeze(0).detach().cpu().numpy())
            vis = apply_ad_scoremap(vis, mask)
            vis = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)  # BGR
            save_vis = os.path.join(save_path, 'imgs', cls_name[0], cls, f"win_anomaly_map")
            if not os.path.exists(save_vis):
                os.makedirs(save_vis)
            cv2.imwrite(os.path.join(save_vis, filename), vis)
            ##########################################
            win_avg_anomaly_map = (w_anomaly_map + anomaly_map)/2
            max_win_anomaly_map = torch.max(w_anomaly_map)
            max_win_anomaly_map = max_win_anomaly_map.unsqueeze(0).to(device)
            win_avg_text_probs = (text_probs + max_win_anomaly_map) / 2#
            ################# visualization ##################
            path = items['img_path']
            cls = path[0].split('/')[-2]
            filename = path[0].split('/')[-1]
            vis = cv2.cvtColor(cv2.resize(cv2.imread(path[0]), (img_size, img_size)), cv2.COLOR_BGR2RGB)  # RGB
            mask = normalize(win_avg_anomaly_map[0].squeeze(0).detach().cpu().numpy())
            vis = apply_ad_scoremap(vis, mask)
            vis = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)  # BGR
            save_vis = os.path.join(save_path, 'imgs', cls_name[0], cls)
            if not os.path.exists(save_vis):
                os.makedirs(save_vis)
            cv2.imwrite(os.path.join(save_vis, filename), vis)
            ######################################################
            results['pr_sp'].extend(win_avg_text_probs.detach().cpu())
            results['anomaly_maps'].append(win_avg_anomaly_map.detach().cpu().numpy())

    #     end_time = time.time()  # 记录结束时间
    #     inference_time = (end_time - start_time) * 1000  # 转换为毫秒
    #     print(f" inference time: {inference_time:.2f} ms")
    #     total_time += inference_time
    # avg_inference_time = total_time / num_images  # 计算平均推理时间
    # print(f"Average inference time per image: {avg_inference_time:.2f} ms")

    table_ls = []
    auroc_sp_ls = []
    auroc_px_ls = []
    f1_sp_ls = []
    f1_px_ls = []
    aupro_ls = []
    ap_sp_ls = []
    ap_px_ls = []
    for obj in obj_list:
        table = []
        gt_px = []
        pr_px = []
        gt_sp = []
        pr_sp = []
        pr_sp_tmp = []
        table.append(obj)
        for idxes in range(len(results['cls_names'])):
            if results['cls_names'][idxes] == obj:
                #pixel
                gt_px.append(results['imgs_masks'][idxes].squeeze(1).numpy())
                pr_px.append(results['anomaly_maps'][idxes])
                #image
                pr_sp_tmp.append(np.max(results['anomaly_maps'][idxes]))
                gt_sp.append(results['gt_sp'][idxes])
                pr_sp.append(results['pr_sp'][idxes])
        gt_px = np.array(gt_px)
        gt_sp = np.array(gt_sp)
        ###########################
        pr_px_array = np.array(pr_px)
        if np.isnan(pr_px_array).any():
            mean_pr_px_array = np.nanmean(pr_px_array)
            pr_px_array = np.nan_to_num(pr_px_array, nan=mean_pr_px_array)
        pr_px = pr_px_array
        ##################################
        pr_sp_array = np.array(pr_sp)
        if np.isnan(pr_sp_array).any():
            mean_pr_sp_array = np.nanmean(pr_sp_array)
            pr_sp_array = np.nan_to_num(pr_sp_array, nan=mean_pr_sp_array)
        pr_sp = pr_sp_array
        ##################################
        auroc_px = roc_auc_score(gt_px.ravel(), pr_px.ravel())
        auroc_sp = roc_auc_score(gt_sp, pr_sp)
        ap_sp = average_precision_score(gt_sp, pr_sp)
        ap_px = average_precision_score(gt_px.ravel(), pr_px.ravel())

        # # f1_sp
        precisions, recalls, thresholds = precision_recall_curve(gt_sp, pr_sp)
        f1_scores = (2 * precisions * recalls) / (precisions + recalls)
        f1_sp = np.max(f1_scores[np.isfinite(f1_scores)])
        # f1_px
        precisions, recalls, thresholds = precision_recall_curve(gt_px.ravel(), pr_px.ravel())
        f1_scores = (2 * precisions * recalls) / (precisions + recalls)
        f1_px = np.max(f1_scores[np.isfinite(f1_scores)])
        # aupro
        if len(gt_px.shape) == 4:
            gt_px = gt_px.squeeze(1)
        if len(pr_px.shape) == 4:
            pr_px = pr_px.squeeze(1)
        aupro = cal_pro_score(gt_px, pr_px)

        table.append(str(np.round(auroc_px * 100, decimals=1)))
        table.append(str(np.round(f1_px * 100, decimals=1)))
        table.append(str(np.round(ap_px * 100, decimals=1)))
        table.append(str(np.round(aupro * 100, decimals=1)))
        table.append(str(np.round(auroc_sp * 100, decimals=1)))
        table.append(str(np.round(f1_sp * 100, decimals=1)))
        table.append(str(np.round(ap_sp * 100, decimals=1)))

        table_ls.append(table)
        auroc_px_ls.append(auroc_px)
        f1_px_ls.append(f1_px)
        ap_px_ls.append(ap_px)
        aupro_ls.append(aupro)
        auroc_sp_ls.append(auroc_sp)
        f1_sp_ls.append(f1_sp)
        ap_sp_ls.append(ap_sp)


    table_ls.append(['mean', str(np.round(np.mean(auroc_px_ls) * 100, decimals=1)),
                     str(np.round(np.mean(f1_px_ls) * 100, decimals=1)), str(np.round(np.mean(ap_px_ls) * 100, decimals=1)),
                     str(np.round(np.mean(aupro_ls) * 100, decimals=1)), str(np.round(np.mean(auroc_sp_ls) * 100, decimals=1)),
                     str(np.round(np.mean(f1_sp_ls) * 100, decimals=1)), str(np.round(np.mean(ap_sp_ls) * 100, decimals=1))])
    results = tabulate(table_ls, headers=['objects', 'auroc_px', 'f1_px', 'ap_px', 'aupro', 'auroc_sp',
                                          'f1_sp', 'ap_sp'], tablefmt="pipe")

    # table_ls.append(['mean', str(np.round(np.mean(auroc_px_ls) * 100, decimals=1)),
    #                          str(np.round(np.mean(auroc_sp_ls) * 100, decimals=1)),
    #                 ])
    # results = tabulate(table_ls, headers=['objects', 'auroc_px',  'auroc_sp',], tablefmt="pipe")

    # Image-level
    # table_ls.append(['mean', str(np.round(np.mean(auroc_sp_ls) * 100, decimals=1)),
    #                  str(np.round(np.mean(f1_sp_ls) * 100, decimals=1)),
    #                  str(np.round(np.mean(ap_sp_ls) * 100, decimals=1))
    #                  ])
    # results = tabulate(table_ls, headers=['objects','auroc_sp','f1_sp','ap_sp'], tablefmt="pipe")

    # Pixel-level
    # table_ls.append(['mean', str(np.round(np.mean(auroc_px_ls) * 100, decimals=1)),
    #                   str(np.round(np.mean(f1_px_ls) * 100, decimals=1)),
    #                   str(np.round(np.mean(ap_px_ls) * 100, decimals=1)),
    #                   str(np.round(np.mean(aupro_ls) * 100, decimals=1))
    #                  ])
    # results = tabulate(table_ls, headers=['objects','auroc_px', 'f1_px', 'ap_px', 'aupro'], tablefmt="pipe")


    logger.info("\n%s", str(results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser("WinVL", add_help=True)
    # paths
    parser.add_argument("--data_path", type=str,
                        default="/mnt/data/Dataset/industry_anomaly_detection/visa/",
                        help="path to test dataset")
    parser.add_argument("--save_path", type=str, default='./results/visa_9/', help='path to save results')
    parser.add_argument("--checkpoint_path", type=str, default='./checkpoint/mvtec_9_mlp_r_0.1/epoch_15.pth',
                        help='path to checkpoint')
    parser.add_argument("--dataset", type=str, default='visa')
    parser.add_argument("--image_size", type=int, default=518, help="image size")
    parser.add_argument("--depth", type=int, default=9, help="image size")
    parser.add_argument("--n_ctx", type=int, default=12, help="zero shot")
    parser.add_argument("--t_n_ctx", type=int, default=4, help="zero shot")
    parser.add_argument("--seed", type=int, default=111, help="random seed")
    parser.add_argument("--sigma", type=int, default=8, help="zero shot")
    parser.add_argument("--features_list", type=int, nargs="+", default=[6, 12, 18, 24], help="features used")
    #window
    parser.add_argument("--winsize", type=int, default=27, help="random seed")
    parser.add_argument("--stride", type=int, default=10, help="zero shot")
    parser.add_argument("--patchsize", type=int, default=14, help="zero shot")
    args = parser.parse_args()
    setup_seed(args.seed)
    test(args)
