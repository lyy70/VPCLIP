import lib
import torch
import argparse
import torch.nn.functional as F
from prompt_ensemble import CLIP_PromptLearner
from loss import FocalLoss, BinaryDiceLoss
from dataset import Dataset
from logger import get_logger
from tqdm import tqdm
import numpy as np
import os
import random
from utils import get_transform, PatchAttentionRefinement

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
def separation_loss(n_feat, a_feat):
    n = F.normalize(n_feat.detach(), dim=-1)
    a = F.normalize(a_feat, dim=-1)
    sim = (n * a).sum(dim=-1)
    topk = torch.topk(sim, k=20, dim=1).values
    return topk.mean()

def text_margin_loss(text_features, margin=0.3):
    text_n = F.normalize(text_features[:,0,:],dim=-1)
    text_a = F.normalize(text_features[:,1,:],dim=-1)
    sim = (text_n * text_a).sum(dim=-1)
    loss = F.relu(sim - margin)
    return loss.mean()

device = "cuda:0" if torch.cuda.is_available() else "cpu"

def train(args):
    logger = get_logger(args.save_path, name='train', mode='w')
    logger.info("========== Training Configuration ==========")
    for arg, value in vars(args).items():
        logger.info(f"{arg}: {value}")
    ###########################################################
    if hasattr(args, "seed"):
        setup_seed(args.seed)
        logger.info(f"Random seed set to {args.seed}")
    ###########################################################
    CLIP_parameters = {"Prompt_length": args.n_ctx,#12
                       "learnabel_text_embedding_depth": args.depth,#9
                       "learnabel_text_embedding_length": args.t_n_ctx}#4
    ###########################################################
    logger.info("Loading CLIP model...")
    model, _ = lib.load("ViT-L/14@336px", device='cpu', design_details=CLIP_parameters)
    model.eval()
    ###########################################################
    logger.info("Initializing prompt learner...")
    prompt_learner = CLIP_PromptLearner(model.to("cpu"), CLIP_parameters).to(device)
    prompt_learner.to(device)
    model.to(device)

    model.visual.DAPM_replace(DPAM_layer = 20)
    attn_n = PatchAttentionRefinement(dim=768).to(device)
    attn_a = PatchAttentionRefinement(dim=768).to(device)
    ###########################################################
    loss_focal = FocalLoss()
    loss_dice = BinaryDiceLoss()

    optimizer = torch.optim.Adam([
        {'params': prompt_learner.parameters(), 'lr': args.learning_rate},
        {'params': attn_n.parameters(), 'lr': args.learning_rate},
        {'params': attn_a.parameters(), 'lr': args.learning_rate},
    ], betas=(0.5, 0.999))

    model.eval()
    prompt_learner.train()
    attn_n.train()
    attn_a.train()
    ###########################################################
    preprocess, target_transform = get_transform(args)
    train_data = Dataset(root=args.train_data_path, transform=preprocess, target_transform=target_transform,
                         dataset_name=args.dataset)
    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=args.batch_size, shuffle=True)

    loss_list = []
    image_loss_list = []
    for epoch in tqdm(range(args.epoch)):
        model.eval()
        for items in train_dataloader:
            image = items['img'].to(device)
            label =  items['anomaly']
            gt = items['img_mask'].squeeze().to(device)
            gt[gt > 0.5] = 1
            gt[gt <= 0.5] = 0

            with torch.no_grad():
                ###iamge_feature[8,768] patch_features[8,1369,768],text_feature[1,2,768]
                image_feature, patch_feature_v = model.encode_image(image, args.features_list, DPAM_layer = 20)
                image_feature = image_feature / image_feature.norm(dim=-1, keepdim=True)
                patch_feature_v = patch_feature_v / patch_feature_v.norm(dim=-1, keepdim=True)
                patch_feature_perm = patch_feature_v.permute(0, 2, 1)
                B, C, N = patch_feature_perm.shape
                patch_H = patch_W = int(N ** 0.5)  # 37
                gt_small = F.interpolate(gt.unsqueeze(1), size=(patch_H, patch_W), mode='nearest')  # [8, 1, 37, 37]
                mask = gt_small.view(B, -1, 1).float()
                inv_mask = 1 - mask
                mask = mask / (mask.sum(dim=1, keepdim=True) + 1e-6)
                inv_mask = inv_mask / (inv_mask.sum(dim=1, keepdim=True) + 1e-6)
            #MGAM
            normal_mlp_patch = attn_n(patch_feature_v, inv_mask)
            abnormal_mlp_patch = attn_a(patch_feature_v, mask)

            sep_loss = separation_loss(normal_mlp_patch, abnormal_mlp_patch)

            #prompts[2,77,768](可学习提示embedding) tokenized_prompts [2,77]（索引） compound_prompts_text（深度提示）ParameterList[8]4*768
            #VCPR
            prompts, tokenized_prompts, compound_prompts_text = prompt_learner(
                cls_id=None,
                normal_text=normal_mlp_patch,
                abnormal_text=abnormal_mlp_patch
            )
            text_features = model.encode_text_learn(prompts, tokenized_prompts, compound_prompts_text).float()
            text_features = torch.stack(torch.chunk(text_features, dim = 0, chunks = 2), dim = 1)
            text_features = text_features/text_features.norm(dim=-1, keepdim=True)

            text_probs = image_feature.unsqueeze(1) @ text_features.permute(0, 2, 1)
            text_probs = text_probs[:, 0, ...]/0.07
            text_probs = text_probs.squeeze()
            image_loss = F.cross_entropy(text_probs.squeeze(), label.long().to(device))
            image_loss_list.append(image_loss.item())

            anomaly_map = patch_feature_v @ text_features.permute(0, 2, 1)
            anomaly_map = (anomaly_map / 0.07).softmax(-1)
            B, L, C = anomaly_map.shape
            H = int(np.sqrt(L))
            anomaly_map = F.interpolate(anomaly_map.permute(0, 2, 1).view(B, 2, H, H),
                                        size=args.image_size, mode='bilinear', align_corners=True)

            pixel_loss = 0
            pixel_loss += loss_focal(anomaly_map, gt)
            pixel_loss += loss_dice(anomaly_map[:, 1, :, :], gt)
            pixel_loss += loss_dice(anomaly_map[:, 0, :, :], 1 - gt)

            t_margin = text_margin_loss(text_features)

            optimizer.zero_grad()
            total_loss = (
                    args.k * pixel_loss +
                    (1 - args.k) * image_loss +
                    0.02 * t_margin +
                    0.02 * sep_loss
            )
            total_loss.backward()
            optimizer.step()
            loss_list.append(total_loss.item())
        ###########################################################
        if (epoch + 1) % args.print_freq == 0:
            logger.info('epoch [{}/{}], '
                        'loss:{:.4f}, '
                        'image_loss:{:.4f}'.format(
                        epoch + 1,
                        args.epoch,
                        np.mean(loss_list),
                        np.mean(image_loss_list)))

        if (epoch + 1) % args.save_freq == 0:
            ckp_path = os.path.join(args.save_path, 'epoch_' + str(epoch + 1) + '.pth')
            torch.save({
                "prompt_learner": prompt_learner.state_dict(),
            }, ckp_path)
        ###########################################################

if __name__ == '__main__':
    parser = argparse.ArgumentParser("WinVL", add_help=True)
    parser.add_argument("--train_data_path", type=str, default="/mnt/data/Dataset/industry_anomaly_detection/visa/", help="train dataset path")
    parser.add_argument("--save_path", type=str, default='./checkpoint/visa_9_mlp/', help='path to save results')
    parser.add_argument("--dataset", type=str, default='visa', help="train dataset name")
    parser.add_argument("--depth", type=int, default=9)
    parser.add_argument("--n_ctx", type=int, default=12)
    parser.add_argument("--t_n_ctx", type=int, default=4)
    parser.add_argument("--features_list", type=int, nargs="+", default=[6, 12, 18, 24])
    parser.add_argument("--epoch", type=int, default=15, help="epochs")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="learning rate")
    parser.add_argument("--batch_size", type=int, default=6, help="batch size")
    parser.add_argument("--image_size", type=int, default=518, help="image size")
    parser.add_argument("--print_freq", type=int, default=1, help="print frequency")
    parser.add_argument("--save_freq", type=int, default=1, help="save frequency")
    parser.add_argument("--k", type=float, default=0.8, help="save frequency")
    parser.add_argument("--seed", type=int, default=111, help="random seed")
    args = parser.parse_args()
    setup_seed(args.seed)
    train(args)
